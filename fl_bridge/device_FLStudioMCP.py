# name=fLMCP Bridge
# supportedDevices=fLMCP Bridge
# url=https://github.com/geezoria/FLStudioMCP
# receiveFrom=fLMCP Bridge

"""FL Studio controller for the fLMCP protocol 2 file transport.

FL executes commands and advances automation from its controller callbacks.
OnIdle polls the command file, and a reserved MIDI CC can also wake the bridge.
The companion ComposeWithLLM.pyscript handles piano-roll file requests separately.
"""

import json
import math
import os
import re
import sys
import time
import traceback
from pathlib import Path

# FL Studio API — available when running inside FL Studio. Wrapped so this file
# can also be imported outside FL (e.g. by the offline unit tests, which only
# exercise the pure helper functions like colour / version / position mapping).
try:
    import arrangement
    import channels
    import device
    import general
    import midi
    import mixer
    import patterns
    import playlist
    import plugins
    import transport
    import ui
    _IN_FL_STUDIO = True
except ImportError:  # pragma: no cover - exercised only outside FL Studio
    arrangement = channels = device = general = midi = None
    mixer = patterns = playlist = plugins = transport = ui = None
    _IN_FL_STUDIO = False


# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------

BRIDGE_VERSION = "2.1.0"
PROTOCOL = 2
MAX_COMMAND_BYTES = 16 * 1024 * 1024
MAX_BATCH_ACTIONS = 32
# The only actions that run while FL loads a project or a plugin; see _must_wait().
_SAFE_WHILE_BUSY = frozenset(("meta.ping", "meta.info", "project.loadStatus"))
MAX_LOG_BYTES = 64 * 1024
WAKE_STATUS = 0xBF
WAKE_CONTROLLER = 119


_SCRIPT_FILENAME = "device_FLStudioMCP.py"


def _has_file(path):
    try:
        with open(path, "rb") as handle:
            return bool(handle.read(1))
    except Exception:
        return False


def _script_dir():
    env = getattr(os, "environ", None)
    expandvars = getattr(getattr(os, "path", None), "expandvars", None)
    if env is not None and hasattr(env, "get"):
        override = (env.get("FLMCP_BRIDGE_DIR") or "").strip()
        if override:
            try:
                expanded = expandvars(override) if callable(expandvars) else override
                return Path(expanded).expanduser()
            except Exception:
                pass
    script_file = globals().get("__file__")
    if script_file:
        try:
            path = Path(script_file)
            if path.is_absolute():
                return path.parent
            abspath = getattr(getattr(os, "path", None), "abspath", None)
            if callable(abspath):
                return Path(abspath(path)).parent
        except Exception:
            pass
    # FL Studio executes controller scripts as <string> without __file__, but
    # appends the loaded script's own hardware folder to sys.path and sets cwd
    # to it — including for custom user data folders and OneDrive Documents.
    for entry in reversed(getattr(sys, "path", ()) or ()):
        if not entry or not isinstance(entry, str) or entry.lower().endswith(".zip"):
            continue
        try:
            candidate = Path(entry)
            if _has_file(candidate / _SCRIPT_FILENAME):
                return candidate
        except Exception:
            continue
    getcwd = getattr(os, "getcwd", None)
    if callable(getcwd):
        try:
            cwd = Path(getcwd())
            if _has_file(cwd / _SCRIPT_FILENAME):
                return cwd
        except Exception:
            pass
    if env is not None and hasattr(env, "get"):
        user_data = (env.get("FLMCP_USER_DATA_DIR") or "").strip()
        if user_data:
            try:
                expanded = expandvars(user_data) if callable(expandvars) else user_data
                return Path(expanded).expanduser() / "FL Studio" / "Settings" / "Hardware" / "fLMCP Bridge"
            except Exception:
                pass
    try:
        home = Path.home()
    except Exception:
        fallback = (env.get("USERPROFILE") or env.get("HOME")) if (env is not None and hasattr(env, "get")) else None
        home = Path(fallback or ".")
    return home / "Documents" / "Image-Line" / "FL Studio" / "Settings" / "Hardware" / "fLMCP Bridge"


SCRIPT_DIR = _script_dir()
COMMAND_FILE = SCRIPT_DIR / "mcp_command.json"
RESPONSE_FILE = SCRIPT_DIR / "mcp_response.json"
HEARTBEAT_FILE = SCRIPT_DIR / "mcp_heartbeat.json"
LOG_FILE = SCRIPT_DIR / "fLMCP_log.txt"


def _piano_roll_dir():
    """Folder of the piano-roll request queue.

    FLMCP_BRIDGE_DIR may point the bridge somewhere else, but the piano-roll
    script and the server keep the queue in FL's own "Piano roll scripts" folder,
    so look at their overrides first, then fall back to the bridge's grandparent.
    """
    env = getattr(os, "environ", None)
    expandvars = getattr(getattr(os, "path", None), "expandvars", None)
    if env is not None and hasattr(env, "get"):
        try:
            override = (env.get("FLMCP_PIANO_ROLL_DIR") or "").strip()
            if override:
                return Path(expandvars(override) if callable(expandvars) else override).expanduser()
            user_data = (env.get("FLMCP_USER_DATA_DIR") or "").strip()
            if user_data:
                expanded = expandvars(user_data) if callable(expandvars) else user_data
                return Path(expanded).expanduser() / "FL Studio" / "Settings" / "Piano roll scripts"
        except Exception:
            pass
    return SCRIPT_DIR.parent.parent / "Piano roll scripts"


PIANO_ROLL_DIR = _piano_roll_dir()
PR_REQUEST = PIANO_ROLL_DIR / "fLMCP_request.json"
PR_STATE = PIANO_ROLL_DIR / "fLMCP_state.json"


# ----------------------------------------------------------------------------
# Global state
# ----------------------------------------------------------------------------

_started_at = time.monotonic()
_idle_calls = 0
_midi_wakes = 0
_last_id = 0
_waiting_id = None  # the command _must_wait() is holding back
_last_heartbeat = float("-inf")
_last_command = None


def _new_session_nonce():
    # Stdlib only: clock, pid and object address are enough to tell two controller
    # instances apart (it is not a secret).
    try:
        pid = os.getpid()
    except Exception:
        pid = 0
    return "%x-%x-%x" % (int(time.time() * 1000000), pid & 0xFFFFFF, id(object()) & 0xFFFFFF)


_SESSION_NONCE = _new_session_nonce()
_processing = False
_pending_response = None
_auto_jobs = []          # pending non-blocking automation jobs (see automation section)
_auto_state = None       # None, "arm", "start", "roll" or "finish" (see _process_automation)
_auto_since = 0.0        # monotonic time when _auto_state last changed
_LAST_PROJECT_LOAD = None    # {"status", "state", "ok", "ts"} from the last OnProjectLoad call
# Note On/Off arriving on the fLMCP port: None = leave them to FL untouched (default),
# True = pass them through for the Step Edit cursor, False = swallow them (event.handled).
_STEP_EDIT_PASSTHROUGH = None


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------

def _log(msg):
    try:
        line = ("[fLMCP] %s\n" % msg).encode("utf-8", errors="replace")[:MAX_LOG_BYTES]
        try:
            with open(LOG_FILE, "rb") as log_file:
                length = len(log_file.read(MAX_LOG_BYTES))
        except Exception:
            length = 0
        mode = "wb" if length + len(line) > MAX_LOG_BYTES else "ab"
        with open(LOG_FILE, mode) as log_file:
            log_file.write(line)
    except Exception:
        pass


_NAMED_COLORS = {
    "red": 0xFF0000, "orange": 0xFFA500, "yellow": 0xFFFF00,
    "green": 0x008000, "teal": 0x008080, "cyan": 0x00FFFF,
    "blue": 0x0000FF, "indigo": 0x4B0082, "purple": 0x800080,
    "pink": 0xFFC0CB, "magenta": 0xFF00FF, "white": 0xFFFFFF,
    "gray": 0x808080, "grey": 0x808080, "dark": 0x24282C,
    "gold": 0xFFD700, "lime": 0x00FF00,
}


def _color_to_int(color, strict=False):
    """Convert a named color, '#RRGGBB', 'rgb(r,g,b)', [r,g,b] or int to FL's colour integer.

    FL Studio stores colours as 0xRRGGBB (red in the high byte) — verified
    against `utils.RGBToColor(255, 0, 0) == 0xFF0000`. Earlier versions of this
    bridge used 0xBBGGRR, which swapped red and blue in FL.
    """
    try:
        if isinstance(color, bool):
            raise ValueError()
        if isinstance(color, int):
            if not 0 <= color <= 0xFFFFFF:
                raise ValueError()
            return color
        parts = None
        if isinstance(color, (list, tuple)):
            parts = color
        else:
            s = str(color).strip().lower()
            if s in _NAMED_COLORS:
                return _NAMED_COLORS[s]
            if re.fullmatch(r"#[0-9a-f]{6}", s):
                return int(s[1:], 16)
            if s.startswith("rgb(") and s.endswith(")"):
                parts = s[4:-1].split(",")
            elif s.startswith("[") and s.endswith("]"):
                parts = s[1:-1].split(",")
            else:
                return _color_to_int(int(s, 0), strict=True)
        if len(parts) != 3 or not all(re.fullmatch(r"[0-9]+", str(part).strip()) for part in parts):
            raise ValueError()
        r, g, b = map(int, parts)
        if not all(0 <= channel <= 255 for channel in (r, g, b)):
            raise ValueError()
        return (r << 16) | (g << 8) | b
    except (ValueError, TypeError):
        if strict:
            raise ValueError("Invalid color %r. Use a named color, #RRGGBB, rgb(r,g,b), or 0..0xFFFFFF." % color)
        return 0


def _int_to_color_hex(color):
    """Convert FL's 0xRRGGBB colour integer to '#RRGGBB'."""
    color = int(color) & 0xFFFFFF
    r = (color >> 16) & 0xFF
    g = (color >> 8) & 0xFF
    b = color & 0xFF
    return "#%02X%02X%02X" % (r, g, b)


def _bool_int(value):
    return 1 if value else 0


def _safe(fn, *a, **kw):
    try:
        return fn(*a, **kw)
    except Exception:
        return None


def _pattern_length(index):
    fn = getattr(patterns, "getPatternLength", None)
    return _safe(fn, index) if callable(fn) else None


def _fl_is_busy():
    """True while FL loads a project or a plugin, or waits in a modal dialog."""
    fn = getattr(general, "safeToEdit", None)
    return callable(fn) and _safe(fn) in (0, False)


def _plugin_is_valid(idx, slot, ug):
    fn = getattr(plugins, "isValid", None)
    return bool(_safe(fn, idx, slot, ug)) if callable(fn) else False


def _api_version():
    version = _safe(general.getVersion)
    return version if isinstance(version, int) else 0


# ----------------------------------------------------------------------------
# File transport (standalone because FL loads this script directly)
# ----------------------------------------------------------------------------

def _read_command():
    global _last_command
    try:
        with open(COMMAND_FILE, "rb") as command_file:
            raw = command_file.read(MAX_COMMAND_BYTES + 1)
        if raw and raw != _last_command and len(raw) <= MAX_COMMAND_BYTES:
            request = json.loads(raw.decode("utf-8"))
            if isinstance(request, dict):
                _last_command = raw
                return request
    except Exception:
        pass
    return {}


def _finite_json(value):
    """Replace NaN/Infinity (not valid JSON) with None, recursively."""
    if isinstance(value, float):
        return value if (math.isfinite(value)) else None
    if isinstance(value, dict):
        return {k: _finite_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_json(v) for v in value]
    return value


def _write_json(path, data):
    body = json.dumps(_finite_json(data), ensure_ascii=True, separators=(",", ":"), allow_nan=False) + "\n"
    with open(path, "w", encoding="utf-8", newline="\n") as output:
        output.write(body)


def _heartbeat_sync_telemetry():
    if _fl_is_busy():
        return {"changed_flag": None}  # a project that is still loading counts as changed
    changed_flag = (
        _safe(general.getChangedFlag)
        if general is not None and hasattr(general, "getChangedFlag")
        else None
    )
    if isinstance(changed_flag, bool) or not isinstance(changed_flag, int):
        changed_flag = None
    telemetry = {"changed_flag": changed_flag}
    if general is not None and hasattr(general, "getProjectTitle"):
        title = _safe(general.getProjectTitle)
        if isinstance(title, str):
            telemetry["project_title"] = title
    return telemetry


def _bridge_status():
    fl_version = _safe(lambda: ui.getVersion())
    return {
        "bridge_version": BRIDGE_VERSION,
        "protocol": PROTOCOL,
        "session_nonce": _SESSION_NONCE,
        "api_version": _safe(lambda: general.getVersion()),
        "fl_version": fl_version if isinstance(fl_version, str) and fl_version else "unknown",
        "idle_calls": _idle_calls,
        "midi_wakes": _midi_wakes,
        "automation": _auto_state,
        "last_project_load": _LAST_PROJECT_LOAD,
        "busy": _fl_is_busy(),
    }


def _heartbeat_status():
    # The heartbeat carries last_project_load only once FL reported a load, so
    # older servers see the same keys as before.
    status = _bridge_status()
    if status["last_project_load"] is None:
        del status["last_project_load"]
    status.update(_heartbeat_sync_telemetry())
    return status


def _write_heartbeat(*, force=False, stopped=False):
    global _last_heartbeat
    now = time.monotonic()
    if not force and now - _last_heartbeat < 1.0:
        return
    try:
        _write_json(HEARTBEAT_FILE, {
            **_heartbeat_status(),
            "pid": _safe(lambda: os.getpid()),
            "last_id": _last_id,
            "waiting_id": _waiting_id,
            "ts": 0 if stopped else time.time(),
        })
        _last_heartbeat = now
    except Exception as e:
        _log("heartbeat write failed: %s" % e)


def _action_response(request, *, include_traceback=True):
    try:
        if not isinstance(request, dict):
            raise ValueError("action must be an object")
        action = request.get("action")
        params = request.get("params", {})
        if not isinstance(action, str) or not isinstance(params, dict):
            raise ValueError("expected a string action and an object params")
        return {"ok": True, "result": _execute(action, params)}
    except Exception as e:
        _log("action failed: %s" % e)
        response = {"ok": False, "error": "%s: %s" % (type(e).__name__, e)}
        if include_traceback:
            response["traceback"] = traceback.format_exc(limit=3)
        return response


def _must_wait(request):
    """Whether to hold a command back until FL is done loading or its dialog is answered.

    On Windows, FL runs this script on its MIDI input thread. While the UI thread
    loads a project or a plugin, a call that reads a channel or a plugin can hit an
    object that isn't complete, and FL crashes.
    """
    items = request["batch"] if isinstance(request.get("batch"), list) else [request]
    return (any(not isinstance(item, dict) or item.get("action") not in _SAFE_WHILE_BUSY for item in items)
            and _fl_is_busy())


def _poll_command():
    global _last_command, _last_id, _pending_response, _waiting_id
    request = _read_command()
    request_id = request.get("id")
    if type(request_id) is not int or request_id <= _last_id:
        return
    target = request.get("target_nonce")
    if isinstance(target, str) and target and target != _SESSION_NONCE:
        return  # aimed at another (e.g. pre-restart) controller instance
    if _must_wait(request):
        _last_command = None  # read it again on the next tick
        if _waiting_id != request_id:
            _waiting_id = request_id  # tells the server that the command hasn't run
            _write_heartbeat(force=True)
        return
    was_waiting = _waiting_id is not None
    _waiting_id = None
    _last_id = request_id  # Record before dispatch, even if writing the response fails.
    if was_waiting:
        _write_heartbeat(force=True)
    start = time.monotonic()
    if request.get("protocol") != PROTOCOL:
        response = {"ok": False, "error": "expected protocol 2"}
    elif "batch" in request:
        batch = request["batch"]
        if not isinstance(batch, list) or len(batch) > MAX_BATCH_ACTIONS:
            response = {"ok": False, "error": "expected a batch of at most %d actions" % MAX_BATCH_ACTIONS}
        else:
            response = {"ok": True, "results": [
                _action_response(item, include_traceback=False) for item in batch
            ]}
    else:
        response = _action_response(request)
    elapsed_ms = round((time.monotonic() - start) * 1000, 3)
    response["id"] = request_id
    response["session_nonce"] = _SESSION_NONCE
    if "results" not in response:
        response["elapsed_ms"] = elapsed_ms
    try:
        _pending_response = json.dumps(
            _finite_json(response), ensure_ascii=True, separators=(",", ":"), allow_nan=False
        ) + "\n"
    except Exception as e:
        _pending_response = json.dumps({
            "id": request_id, "ok": False, "error": "cannot serialize response: %s" % e,
            "elapsed_ms": elapsed_ms,
        }) + "\n"


def _run_bridge_tick():
    global _processing, _pending_response
    if _processing:
        return
    _processing = True
    try:
        _poll_command()
        if _pending_response is not None:
            try:
                with open(RESPONSE_FILE, "w", encoding="utf-8", newline="\n") as response_file:
                    response_file.write(_pending_response)
                _pending_response = None
            except Exception as e:
                _log("response write failed: %s" % e)
        _process_automation()
    except Exception as e:
        _log("bridge tick failed: %s" % e)
    finally:
        try:
            _write_heartbeat()
        finally:
            _processing = False


# ----------------------------------------------------------------------------
# Handlers — on Windows these run on FL's MIDI input thread, not its UI thread
# ----------------------------------------------------------------------------

def _execute(action, params):
    """Dispatch action -> result dict. Raises on error."""
    h = _HANDLERS.get(action)
    if h is None:
        raise ValueError("unknown action: %s" % action)
    return h(params or {})


# ---- meta -------------------------------------------------------------------

_API_MODULES = (
    "arrangement", "channels", "device", "general", "midi", "mixer",
    "patterns", "playlist", "plugins", "transport", "ui",
)
_OPTIONAL_API_MODULES = ("screen", "launchMapPages", "utils", "enveditor")


def h_meta_ping(_):
    return {
        "ok": True,
        **_bridge_status(),
        "uptime_sec": round(time.monotonic() - _started_at, 1),
        "script_dir": str(SCRIPT_DIR),
    }


def h_meta_info(_):
    return {
        **_bridge_status(),
        "api_modules": list(_API_MODULES),
        "script_dir": str(SCRIPT_DIR),
        "transport": "file",
        "command_file": str(COMMAND_FILE),
        "response_file": str(RESPONSE_FILE),
        "heartbeat_file": str(HEARTBEAT_FILE),
    }


def h_meta_introspect(params):
    requested = params.get("modules")
    if requested is not None and (
        not isinstance(requested, list) or any(not isinstance(name, str) for name in requested)
    ):
        raise ValueError("modules must be a list of module names")
    modules = {}
    for name in _API_MODULES + _OPTIONAL_API_MODULES:
        if requested is not None and name not in requested:
            continue
        module = globals().get(name) if name in _API_MODULES else _safe(__import__, name)
        if module is None:
            continue
        callables = []
        constants = {}
        for attribute in dir(module):
            if attribute.startswith("_"):
                continue
            value = _safe(getattr, module, attribute)
            if callable(value):
                doc = _safe(getattr, value, "__doc__")
                callables.append({"name": attribute, "doc": doc[:400] if isinstance(doc, str) else ""})
            elif name == "midi" and type(value) is int:
                constants[attribute] = value
        modules[name] = {"callables": callables}
        if name == "midi":
            modules[name]["constants"] = constants
    return {**_bridge_status(), "python_version": sys.version, "modules": modules}


# ---- transport --------------------------------------------------------------

def _position_unit(unit):
    # FL SONGLENGTH_* constants: 0=MS, 1=S, 2=ABSTICKS, 3=BARS, 4=STEPS, 5=TICKS
    return {"ms": 0, "seconds": 1, "ticks": 2, "bars": 3, "steps": 4}.get(unit, 3)


def _unfocus_plugin():
    """Move focus from a plugin window to the Playlist, so that FL gets the next command.

    Returns the name of the plugin that lost focus, or None."""
    if not (hasattr(ui, "getFocused") and hasattr(ui, "setFocused")):
        return None
    wids = [getattr(midi, n) for n in ("widPlugin", "widPluginEffect", "widPluginGenerator")
            if hasattr(midi, n)]
    if not any(_safe(ui.getFocused, w) for w in wids):
        return None
    name = _safe(ui.getFocusedPluginName) if hasattr(ui, "getFocusedPluginName") else None
    _safe(ui.setFocused, getattr(midi, "widPlaylist", 2))
    return name or "plugin"


def _song_transport():
    """Make transport.* act on the song, not on a focused plugin.

    FL routes start/stop/record to a focused plugin window that has its own
    transport (Edison, Slicex...). Verified on FL 26.1.7: with Edison focused,
    transport.stop() left the song playing. Moving focus to the Playlist first
    fixes it. Returns the plugin name that lost focus, or None."""
    return _unfocus_plugin()


def _with_refocus(result, refocused):
    if refocused:
        result["refocused_from"] = refocused
    return result


def h_transport_start(_):
    refocused = _song_transport()
    # start() toggles play/pause, and isPlaying() still reports the old state
    # until the next callback, so report the state start() switched to.
    was_playing = transport.isPlaying() == 1
    transport.start()
    return _with_refocus({"is_playing": not was_playing}, refocused)


def h_transport_stop(_):
    refocused = _song_transport()
    transport.stop()
    return _with_refocus({"stopped": True}, refocused)


def h_transport_record(_):
    refocused = _song_transport()
    # record() toggles Record arm, and isRecording() lags until the next callback
    # (just like isPlaying() after start()), so report the toggled state directly.
    was_recording = transport.isRecording() == 1
    transport.record()
    return _with_refocus({"is_recording": not was_recording}, refocused)


def h_transport_status(_):
    try:
        tempo = mixer.getCurrentTempo() / 1000.0
    except Exception:
        tempo = None
    return {
        "is_playing": transport.isPlaying() == 1,
        "is_recording": transport.isRecording() == 1,
        "position_ticks": transport.getSongPos(2),
        "position_bars": transport.getSongPos(3),
        "position_seconds": transport.getSongPos(1),
        "loop_mode": "song" if transport.getLoopMode() == 1 else "pattern",
        "bpm": tempo,
        "quarters_per_bar": _beats_per_bar(),
    }


def h_transport_set_position(p):
    unit = p.get("unit", "bars")
    raw = float(p.get("position", 0))
    if not math.isfinite(raw):
        raise ValueError("position must be a finite number")
    pos = max(0.0, raw)
    transport.setSongPos(pos, _position_unit(unit))
    return {"position_bars": transport.getSongPos(3)}


def h_transport_length(_):
    return {
        "ticks": transport.getSongLength(2),
        "seconds": transport.getSongLength(1),
        "ms": transport.getSongLength(0),
        "bars": transport.getSongLength(3),
        "steps": transport.getSongLength(4),
    }


def h_transport_set_loop_mode(p):
    mode = p.get("mode", "pattern")
    target = 1 if mode == "song" else 0
    if transport.getLoopMode() != target:
        transport.setLoopMode()
    return {"mode": mode}


def h_transport_set_playback_speed(p):
    raw = float(p.get("speed", 1.0))
    if not math.isfinite(raw):
        raise ValueError("speed must be a finite number")
    speed = max(0.25, min(4.0, raw))
    transport.setPlaybackSpeed(speed)
    return {"speed": speed}


def h_transport_set_tempo(p):
    bpm = float(p.get("bpm", 140.0))
    general.processRECEvent(
        midi.REC_Tempo,
        int(round(bpm * 1000)),
        midi.REC_Control | midi.REC_UpdateControl,
    )
    return {"bpm": mixer.getCurrentTempo() / 1000.0}


def _fpt(name, default=None):
    """Resolve an FPT_* constant if it exists; return `default` otherwise."""
    return getattr(midi, name, default)


def h_transport_tap_tempo(_):
    fpt = _fpt("FPT_TapTempo")
    if fpt is None:
        return {"ok": False, "error": "midi.FPT_TapTempo not available in this FL version"}
    transport.globalTransport(fpt, 1)
    return {"ok": True}


def h_transport_set_time_signature(p):
    num = int(p.get("numerator", 4))
    den = int(p.get("denominator", 4))
    if not 1 <= num <= 32 or den not in (1, 2, 4, 8, 16, 32):
        raise ValueError("Expected numerator 1..32 and a power-of-two denominator 1..32")
    if hasattr(general, "setNumerator") and hasattr(general, "setDenominator"):
        general.setNumerator(num)
        general.setDenominator(den)
        return {"numerator": num, "denominator": den}
    rec_num = getattr(midi, "REC_MainTimeSigNum", None)
    rec_den = getattr(midi, "REC_MainTimeSigDen", None)
    if rec_num is None or rec_den is None:
        return {"ok": False, "error": "REC_MainTimeSig* not available; set via UI or the General Settings.",
                "numerator": num, "denominator": den}
    flags = midi.REC_Control | midi.REC_UpdateControl
    general.processRECEvent(rec_num, num, flags)
    general.processRECEvent(rec_den, den, flags)
    return {"numerator": num, "denominator": den}


def h_transport_toggle_metronome(_):
    fpt = _fpt("FPT_Metronome")
    if fpt is None:
        return {"ok": False, "error": "midi.FPT_Metronome not available"}
    transport.globalTransport(fpt, 1)
    return {"ok": True}


def h_transport_toggle_countdown(_):
    fpt = _fpt("FPT_CountDown") or _fpt("FPT_CountDownBeforeRecording")
    if fpt is None:
        return {"ok": False, "error": "midi.FPT_CountDown* not available"}
    transport.globalTransport(fpt, 1)
    return {"ok": True}


# Recording options: (FPT command, ui getter). FL toggles them; set them to a
# requested state only where it can be read back. Overdub has no getter.
_RECORDING_OPTIONS = {
    "metronome": ("FPT_Metronome", "isMetronomeEnabled"),
    "countdown": ("FPT_CountDown", "isPrecountEnabled"),
    "wait_for_input": ("FPT_WaitForInput", "isStartOnInputEnabled"),
    "loop_record": ("FPT_LoopRecord", "isLoopRecEnabled"),
    "step_edit": ("FPT_StepEdit", "getStepEditMode"),
}


def _recording_options():
    out = {}
    for key, (_fpt_name, getter) in _RECORDING_OPTIONS.items():
        fn = getattr(ui, getter, None)
        value = _safe(fn) if fn else None
        out[key] = None if value is None else bool(value)
    return out


def h_transport_recording_options(_):
    return {"options": _recording_options()}


def h_transport_set_recording_options(p):
    current = _recording_options()
    pending = []
    for key, (fpt_name, getter) in _RECORDING_OPTIONS.items():
        want = p.get(key)
        if want is None:
            continue
        if current.get(key) is None:
            return _unsupported(
                "Setting recording option '%s' (ui.%s)" % (key, getter),
                "an FL Studio version exposing ui.%s" % getter,
            )
        if bool(want) != current[key]:
            fpt = _fpt(fpt_name)
            if fpt is None:
                return _unsupported(
                    "Setting recording option '%s' (midi.%s)" % (key, fpt_name),
                    "an FL Studio version exposing midi.%s" % fpt_name,
                )
            pending.append((key, fpt, bool(want)))
    overdub_fpt = None
    if p.get("toggle_overdub"):
        overdub_fpt = _fpt("FPT_Overdub")
        if overdub_fpt is None:
            return _unsupported(
                "Toggling overdub (midi.FPT_Overdub)",
                "an FL Studio version exposing midi.FPT_Overdub",
            )
    changed = []
    for key, fpt, want_bool in pending:
        transport.globalTransport(fpt, 1)
        changed.append(key)
        current[key] = want_bool
    if overdub_fpt is not None:
        transport.globalTransport(overdub_fpt, 1)
        changed.append("overdub")
    # The ui getters only see a toggle after this callback returns: report the
    # states that were set rather than reading them again.
    return {"changed": changed, "options": current}


def h_transport_step_edit(p):
    """Turn Step Edit on/off (FPT_StepEdit) and choose whether notes arriving on the
    fLMCP port pass through to FL (and so into the Step Edit cursor)."""
    global _STEP_EDIT_PASSTHROUGH
    enabled = p.get("enabled")
    passthrough = p.get("passthrough_notes")
    # Passthrough is the bridge's own state: apply it even when Step Edit can't be read.
    if passthrough is not None:
        _STEP_EDIT_PASSTHROUGH = bool(passthrough)
    getter = getattr(ui, "getStepEditMode", None)
    current = _safe(getter) if getter is not None else None
    current = None if current is None else bool(current)
    changed = False
    if enabled is not None:
        want = bool(enabled)
        if current is None:
            out = _unsupported("Reading Step Edit (ui.getStepEditMode)", "FL Studio 21 (API 28+)")
            out["passthrough_notes"] = _STEP_EDIT_PASSTHROUGH
            return out
        if want != current:
            fpt = _fpt("FPT_StepEdit")
            if fpt is None:
                return _unsupported("midi.FPT_StepEdit", "FL Studio 20+")
            transport.globalTransport(fpt, 1)
            changed = True
        current = want   # the getter lags until this callback returns
    return {"ok": True, "step_edit": current, "changed": changed,
            "passthrough_notes": _STEP_EDIT_PASSTHROUGH}


MAX_JOG_STEPS = 1000


def h_transport_jog(p):
    steps = int(p.get("steps", 0))
    if abs(steps) > MAX_JOG_STEPS:
        raise ValueError("steps must be between -%d and %d, got %d" % (MAX_JOG_STEPS, MAX_JOG_STEPS, steps))
    fpt = _fpt("FPT_Jog")
    if fpt is None:
        return {"ok": False, "error": "midi.FPT_Jog not available"}
    for _ in range(abs(steps)):
        transport.globalTransport(fpt, 1 if steps > 0 else -1)
    return {"steps": steps}


# ---- patterns ---------------------------------------------------------------

def _pattern_max():
    return int(_safe(patterns.patternMax) or 999) if hasattr(patterns, "patternMax") else 999


def _check_pattern_index(index):
    top = _pattern_max()
    if not 1 <= index <= top:
        raise ValueError("pattern index %d out of range (1-%d, 1-based)" % (index, top))
    return index


def _pattern_in_use(index):
    # patternCount() is not an index bound: it is 0 in a fresh project even
    # though "Pattern 1" exists. A pattern is in use once it has content
    # (isPatternDefault, API 23+) or a non-default name.
    if patterns.getPatternName(index) != "Pattern %d" % index:
        return True
    return not patterns.isPatternDefault(index)


def _used_patterns():
    """1-based indices of patterns with content or a custom name, ascending."""
    if not hasattr(patterns, "isPatternDefault"):
        return list(range(1, patterns.patternCount() + 1))
    return [i for i in range(1, _pattern_max() + 1) if _pattern_in_use(i)]


def h_patterns_count(_):
    used = _used_patterns()
    return {"count": len(used), "last_index": used[-1] if used else 0}


def h_patterns_current(_):
    idx = patterns.patternNumber()
    return {"index": idx, "name": patterns.getPatternName(idx)}


def h_patterns_list(_):
    indices = sorted(set(_used_patterns()) | {patterns.patternNumber()})
    out = []
    for i in indices:
        out.append({
            "index": i,
            "name": patterns.getPatternName(i),
            "color": _int_to_color_hex(patterns.getPatternColor(i)),
            "length_steps": _pattern_length(i),
        })
    return {"patterns": out}


def h_patterns_select(p):
    idx = _check_pattern_index(int(p.get("index", 1)))
    patterns.jumpToPattern(idx)
    return {"selected": idx, "name": patterns.getPatternName(idx)}


def h_patterns_create(p):
    name = p.get("name", "")
    used = _used_patterns()
    new_idx = (used[-1] if used else 0) + 1
    _check_pattern_index(new_idx)
    patterns.setPatternName(new_idx, name or ("Pattern %d" % new_idx))
    return {"index": new_idx, "name": patterns.getPatternName(new_idx)}


def h_patterns_rename(p):
    idx = _check_pattern_index(int(p["index"])); name = p.get("name", "")
    patterns.setPatternName(idx, name)
    return {"index": idx, "name": patterns.getPatternName(idx)}


def h_patterns_set_color(p):
    idx = _check_pattern_index(int(p["index"])); color = _color_to_int(p.get("color", "#888888"), strict=True)
    patterns.setPatternColor(idx, color)
    return {"index": idx, "color": _int_to_color_hex(patterns.getPatternColor(idx))}


def h_patterns_delete(p):
    """FL's public Python API has no deletePattern(). Workaround: rename to empty
    and mark as unused — the pattern stays in the pool but is effectively hidden."""
    idx = _check_pattern_index(int(p["index"]))
    patterns.setPatternName(idx, "")
    return {"ok": False,
            "soft_deleted": idx,
            "note": "FL Python API does not expose deletePattern; pattern was renamed to empty."}


def h_patterns_clone(p):
    """clonePattern(index) copies into the next free slot and selects the copy;
    FL 2026 (API 43+) also accepts a destination index."""
    src = _check_pattern_index(int(p["index"]))
    if not hasattr(patterns, "clonePattern"):
        return _unsupported("Cloning patterns (patterns.clonePattern)", "FL Studio 20.9+ (API 20+)")
    dest = p.get("dest_index")
    before = patterns.patternNumber()
    if dest is not None:
        dest = _check_pattern_index(int(dest))
        if _api_version() < 43:
            return _unsupported("Cloning into a chosen pattern", "FL Studio 2026 (26.1.1+)")
        patterns.clonePattern(src, dest)
        new_idx = dest
    else:
        patterns.clonePattern(src)
        new_idx = patterns.patternNumber()
        if new_idx in (before, src):
            used = _used_patterns()
            if used:
                new_idx = used[-1]
    patterns.setPatternName(new_idx, p.get("new_name") or (patterns.getPatternName(src) + " (copy)"))
    return {"source_index": src, "new_index": new_idx, "name": patterns.getPatternName(new_idx)}


STEPS_PER_BEAT = 4  # an FL step is a 16th note


def _beats_per_bar():
    num = _safe(general.getNumerator) if hasattr(general, "getNumerator") else None
    den = _safe(general.getDenominator) if hasattr(general, "getDenominator") else None
    if (not isinstance(num, bool) and not isinstance(den, bool)
            and isinstance(num, (int, float)) and isinstance(den, (int, float))
            and num > 0 and den > 0):
        return float(num) * (4.0 / float(den))
    ppq = _safe(general.getRecPPQ)
    ppb = _safe(general.getRecPPB) if hasattr(general, "getRecPPB") else None
    if ppq and ppb:
        return ppb / ppq
    return 4.0


def _unsupported(feature, needs):
    return {"ok": False, "error": feature + " is not available in this FL Studio version",
            "hint": "Requires " + needs + ". Use fl_introspect to see what this FL build exposes."}


def h_patterns_set_length(p):
    """patterns.setPatternLength(index, steps) exists from FL 2026 (26.1).

    Verified live on 26.1.7: the unit is steps (16 = one 4/4 bar), not beats as
    the API stubs claim.
    """
    index = _check_pattern_index(int(p["index"]))
    if not hasattr(patterns, "setPatternLength"):
        return _unsupported("Setting pattern length", "FL Studio 2026 (26.1+)")
    per_bar = _beats_per_bar() * STEPS_PER_BEAT
    if p.get("steps") is not None:
        steps = float(p["steps"])
    elif p.get("beats") is not None:
        steps = float(p["beats"]) * STEPS_PER_BEAT
    else:
        steps = float(p["bars"]) * per_bar
    steps = int(round(steps))
    if steps < 1:
        raise ValueError("length must be at least one step")
    patterns.setPatternLength(index, steps)
    length = _pattern_length(index)
    return {"ok": True, "index": index, "requested_steps": steps, "length_steps": length,
            "length_beats": round(length / STEPS_PER_BEAT, 3) if length else None,
            "length_bars": round(length / per_bar, 3) if length else None,
            "steps_per_bar": per_bar}


def h_patterns_move(p):
    if not hasattr(patterns, "movePattern"):
        return _unsupported("Moving patterns", "FL API 39")
    direction = int(p.get("direction", 1))
    if direction not in (-1, 1):
        raise ValueError("direction must be -1 or 1")
    patterns.movePattern(direction)
    return h_patterns_current({})


def h_patterns_duplicate_data(p):
    if not hasattr(patterns, "duplicatePatternData"):
        return _unsupported("Duplicating pattern data", "FL API 45")
    index = _check_pattern_index(int(p["index"]))
    patterns.duplicatePatternData(index)
    return {"index": index, "length_steps": _pattern_length(index)}


def h_patterns_clear(p):
    """patterns.clearPattern(index) exists from FL 2026 (26.1.3).

    FL 26.1.7 clears at once. Earlier 2026 builds were reported to ask in a
    modal Confirm dialog first; this call then returns only once the user
    answers, and the server reports a pending confirmation on timeout.
    """
    index = _check_pattern_index(int(p["index"]))
    if not hasattr(patterns, "clearPattern"):
        return _unsupported("Clearing a pattern", "FL Studio 2026 (26.1.3+)")
    patterns.clearPattern(index)
    return {"ok": True, "index": index, "name": patterns.getPatternName(index)}


def h_patterns_find_by_name(p):
    target = (p.get("name") or "").lower().strip()
    for i in _used_patterns():
        if patterns.getPatternName(i).lower() == target:
            return {"index": i, "name": patterns.getPatternName(i)}
    return {"index": None, "name": None}


def h_patterns_jump_next(_):
    patterns.jumpToPattern(min(patterns.patternNumber() + 1, _pattern_max()))
    return h_patterns_current({})


def h_patterns_jump_prev(_):
    patterns.jumpToPattern(max(patterns.patternNumber() - 1, 1))
    return h_patterns_current({})


# ---- channels ---------------------------------------------------------------

def _ch_info(i):
    use_global = True
    # getChannelPitch(index, mode=1) returns the offset in CENTS (the API docs
    # mislabel it "semitones"); divide by 100 for a true semitone value.
    pitch_cents = _safe(channels.getChannelPitch, i, 1, use_global)
    # getChannelVolume(index, mode, useGlobalIndex): mode=False -> normalized
    # 0..1 (what setVolume expects), mode=True -> dB. The index arg comes THIRD.
    return {
        "index": i,
        "name": channels.getChannelName(i, use_global),
        "color": _int_to_color_hex(channels.getChannelColor(i, use_global)),
        "volume": channels.getChannelVolume(i, False, use_global),
        "volume_db": _safe(channels.getChannelVolume, i, True, use_global),
        "pan": channels.getChannelPan(i, use_global),
        "pitch_semitones": round(pitch_cents / 100.0, 4) if pitch_cents is not None else None,
        "pitch_cents": pitch_cents,
        "is_muted": channels.isChannelMuted(i, use_global) == 1,
        "is_solo": channels.isChannelSolo(i, use_global) == 1,
        "is_selected": channels.isChannelSelected(i, use_global) == 1,
        "fx_track": channels.getTargetFxTrack(i, use_global),
        "type": _safe(channels.getChannelType, i, use_global),
    }


def h_channels_count(p):
    return {"count": channels.channelCount(bool(p.get("global_count", True)))}


def h_channels_get_swing(_):
    """channels.getSwing() (FL 2026, API 42): the Channel rack's global swing, 0..1."""
    if not hasattr(channels, "getSwing"):
        return _unsupported("Channel rack swing", "FL Studio 2026 (26.1+)")
    return {"ok": True, "swing": round(float(channels.getSwing()), 4)}


def h_channels_set_swing(p):
    if not hasattr(channels, "setSwing"):
        return _unsupported("Channel rack swing", "FL Studio 2026 (26.1+)")
    amount = max(0.0, min(1.0, float(p["amount"])))
    channels.setSwing(amount)
    return {"ok": True, "swing": round(float(channels.getSwing()), 4)}


def h_channels_reroll_loop_starter(p):
    target = p.get("target", "loop")
    methods = {"loop": "rerollLoopStarterLoop", "steps": "rerollLoopStarterSteps",
               "sample": "rerollLoopStarterSample"}
    if target not in methods:
        raise ValueError("Loop Starter target must be loop, steps or sample")
    method = methods[target]
    if not hasattr(channels, method):
        return _unsupported(f"Loop Starter {target} reroll", f"an FL Studio version with channels.{method}")
    index = p.get("index", -1)
    if type(index) is not int or not -1 <= index < channels.channelCount(True):
        raise ValueError("Loop Starter index must be -1 (all) or a valid global channel index")
    getattr(channels, method)(index, True)
    return {"ok": True, "index": index, "target": target}


def h_channels_info(p):
    return _ch_info(int(p["index"]))


def h_channels_all(_):
    out = []
    for i in range(channels.channelCount(True)):
        out.append(_ch_info(i))
    return {"channels": out}


def h_channels_selected(_):
    idx = channels.selectedChannel(canBeNone=True, indexGlobal=True)
    if idx is None or idx < 0:
        return {"channel": None}
    return {"channel": _ch_info(idx)}


def h_channels_select(p):
    idx = int(p["index"])
    if p.get("exclusive", True):
        channels.selectOneChannel(idx, True)
    else:
        channels.selectChannel(idx, 1, True)
    return {"selected": idx, "name": channels.getChannelName(idx, True)}


def h_channels_set_volume(p):
    # setChannelVolume(index, volume, pickupMode, useGlobalIndex): keep pickup
    # off (0) and use the GLOBAL index — the 3rd positional arg is pickupMode,
    # NOT useGlobalIndex, which earlier versions got wrong.
    channels.setChannelVolume(int(p["index"]), float(p["volume"]), 0, True)
    return _ch_info(int(p["index"]))


def h_channels_set_pan(p):
    channels.setChannelPan(int(p["index"]), float(p["pan"]), 0, True)
    return _ch_info(int(p["index"]))


def h_channels_set_pitch(p):
    idx = int(p["index"])
    semitones = float(p["semitones"])
    # mode 1 = cents. (mode 0 is a factor of the bend range; mode 2 is broken.)
    # The result is clamped to the channel's configured pitch range.
    channels.setChannelPitch(idx, semitones * 100.0, 1, 0, True)
    return _ch_info(idx)


def h_channels_mute(p):
    idx = int(p["index"]); muted = p.get("muted")
    # muteChannel(index, value=-1, useGlobalIndex): value -1 toggles, 0/1 set.
    if muted is None:
        channels.muteChannel(idx, -1, True)
    else:
        channels.muteChannel(idx, 1 if muted else 0, True)
    return {"index": idx, "is_muted": channels.isChannelMuted(idx, True) == 1}


def h_channels_solo(p):
    idx = int(p["index"]); solo = p.get("solo")
    # soloChannel has no value arg (toggle only), so honour an explicit desired
    # state by toggling only when it differs from the current state.
    is_solo = channels.isChannelSolo(idx, True) == 1
    want = (not is_solo) if solo is None else bool(solo)
    if want != is_solo:
        channels.soloChannel(idx, True)
    if is_solo and not want and channels.isChannelSolo(idx, True) == 1:
        # FL 26.1.7: soloChannel() solos (mutes every other channel), but a
        # second call doesn't unsolo. A solo is just "the one unmuted channel",
        # so unsolo the way FL's UI does: unmute every channel.
        for i in range(channels.channelCount(True)):
            channels.muteChannel(i, 0, True)
    return {"index": idx, "is_solo": channels.isChannelSolo(idx, True) == 1}


def _global_to_group_index(index):
    return next((i for i in range(channels.channelCount())
                 if channels.getChannelIndex(i) == index), None)


def _set_channel_name(index, name):
    try:
        channels.setChannelName(index, name, True)
    except TypeError:
        relative = _global_to_group_index(index)
        if relative is None:
            raise ValueError("Open the Channel Rack group containing the target channel, then retry.")
        channels.setChannelName(relative, name)


def _set_channel_color(index, color_int):
    try:
        channels.setChannelColor(index, color_int, True)
    except TypeError:
        relative = _global_to_group_index(index)
        if relative is None:
            raise ValueError("Open the Channel Rack group containing the target channel, then retry.")
        channels.setChannelColor(relative, color_int)


def h_channels_set_name(p):
    idx = int(p["index"]); name = p.get("name", "")
    _set_channel_name(idx, name)
    return _ch_info(idx)


def h_channels_set_color(p):
    idx = int(p["index"])
    _set_channel_color(idx, _color_to_int(p["color"], strict=True))
    return _ch_info(idx)


def h_channels_route_to_mixer(p):
    idx = int(p["index"]); tr = _mixer_track(p["mixer_track"])
    expected_name = p.get("expected_name")
    if expected_name is not None and (not 0 <= idx < channels.channelCount(True)
                                      or channels.getChannelName(idx, True) != expected_name):
        return {"ok": False, "error": f"Channel identity mismatch at index {idx} (expected {expected_name!r})"}
    _set_target_fx_track(idx, tr)
    return {"index": idx, "mixer_track": channels.getTargetFxTrack(idx, True)}


def _set_target_fx_track(index, track):
    try:
        channels.setTargetFxTrack(index, track, True)
    except TypeError:
        relative = _global_to_group_index(index)
        if relative is None:
            raise ValueError("Open the Channel Rack group containing the target channel, then retry.")
        channels.setTargetFxTrack(relative, track)


def h_channels_trigger_note(p):
    idx = int(p["index"]); note = int(p.get("note", 60))
    vel = int(p.get("velocity", 100))
    midi_ch = int(p.get("midi_channel", -1))
    channels.midiNoteOn(idx, note, vel, midi_ch)
    return {"triggered": True, "note": note}


_STEP_PARAMS = {"pitch": "pPitch", "velocity": "pVelocity", "release": "pRelease",
                "fine_pitch": "pFinePitch", "pan": "pPan", "mod_x": "pModX",
                "mod_y": "pModY", "shift": "pShift", "repeat": "pRepeat"}


def _step_address(p):
    index = int(p["index"])
    step = int(p["step"])
    if not 0 <= index < channels.channelCount(True):
        raise ValueError("Channel index out of range")
    length = _pattern_length(patterns.patternNumber())
    if length is None:
        length = 16
    if not 0 <= step < length:
        raise ValueError("Step outside the current pattern")
    return index, step


def h_channels_get_step_params(p):
    if not hasattr(channels, "getCurrentStepParam"):
        return _unsupported("Reading step parameters", "channels.getCurrentStepParam")
    index, step = _step_address(p)
    return {"index": index, "step": step,
            "params": {k: channels.getCurrentStepParam(index, step, getattr(midi, attr), True)
                       for k, attr in _STEP_PARAMS.items() if hasattr(midi, attr)}}


def h_channels_set_step_param(p):
    if not hasattr(channels, "setStepParameterByIndex"):
        return _unsupported("Writing step parameters", "channels.setStepParameterByIndex")
    index, step = _step_address(p)
    key = p["param"]
    if key not in _STEP_PARAMS:
        raise ValueError("Unknown step parameter: " + str(key))
    if not hasattr(midi, _STEP_PARAMS[key]):
        return _unsupported("Step parameter " + key, _STEP_PARAMS[key])
    maximum = {"repeat": 14, "fine_pitch": 240, "shift": general.getRecPPQ() // 4}.get(key, 127)
    value = int(p["value"])
    if not 0 <= value <= maximum:
        raise ValueError("Expected %s in 0..%d" % (key, maximum))
    channels.setStepParameterByIndex(index, patterns.patternNumber(), step,
                                     getattr(midi, _STEP_PARAMS[key]), value, True)
    return {"index": index, "step": step, "param": key, "value": value}


def h_channels_fill_steps(p):
    if not hasattr(channels, "fillEachNSteps"):
        return _unsupported("Filling steps", "channels.fillEachNSteps")
    index = int(p["index"])
    interval = int(p["interval"])
    if not 0 <= index < channels.channelCount(True) or not 1 <= interval <= 512:
        raise ValueError("Expected a global channel index and interval 1..512")
    channels.fillEachNSteps(index, interval, useGlobalIndex=True)
    return h_channels_get_step_sequence({"index": index})


def h_channels_get_grid_bit(p):
    idx = int(p["index"]); pos = int(p["position"])
    return {"value": channels.getGridBit(idx, pos, True) == 1}


def h_channels_set_grid_bit(p):
    idx = int(p["index"]); pos = int(p["position"]); v = bool(p["value"])
    channels.setGridBit(idx, pos, 1 if v else 0, True)
    return {"value": channels.getGridBit(idx, pos, True) == 1}


def _enter_pattern(pattern):
    """If `pattern` is given, jump to it and return the previous pattern index
    (to restore afterwards); otherwise return None. Grid-bit access always
    targets the currently-selected pattern, so this is how we reach another."""
    if pattern is None:
        return None
    prev = patterns.patternNumber()
    patterns.jumpToPattern(int(pattern))
    return prev


def _restore_pattern(prev):
    if prev is not None:
        patterns.jumpToPattern(int(prev))


def h_channels_get_step_sequence(p):
    idx = int(p["index"])
    prev = _enter_pattern(p.get("pattern"))
    try:
        cur = patterns.patternNumber()
        steps = _pattern_length(cur) or 16
        seq = [1 if channels.getGridBit(idx, s, True) else 0 for s in range(steps)]
        return {"steps": seq, "length": steps, "pattern": cur}
    finally:
        _restore_pattern(prev)


def h_channels_set_step_sequence(p):
    idx = int(p["index"]); steps = p.get("steps", [])
    prev = _enter_pattern(p.get("pattern"))
    try:
        for s, v in enumerate(steps):
            channels.setGridBit(idx, s, 1 if v else 0, True)
        return {"written": len(steps), "pattern": patterns.patternNumber()}
    finally:
        _restore_pattern(prev)


def h_channels_clear_step_sequence(p):
    idx = int(p["index"])
    prev = _enter_pattern(p.get("pattern"))
    try:
        steps = _pattern_length(patterns.patternNumber()) or 16
        for s in range(steps):
            channels.setGridBit(idx, s, 0, True)
        return {"cleared": steps, "pattern": patterns.patternNumber()}
    finally:
        _restore_pattern(prev)


def h_channels_quick_quantize(p):
    idx = int(p["index"])
    channels.selectOneChannel(idx, True)
    # quickQuantize(index, startOnly=1, useGlobalIndex): index is REQUIRED.
    channels.quickQuantize(idx, 1, True)
    return {"ok": True}


# ---- mixer -----------------------------------------------------------------

def _mx_info(i):
    return {
        "index": i,
        "name": mixer.getTrackName(i) or ("Master" if i == 0 else ""),
        "volume": mixer.getTrackVolume(i),
        "volume_db": _safe(mixer.getTrackVolume, i, 1),
        "pan": mixer.getTrackPan(i),
        "stereo_separation": mixer.getTrackStereoSep(i),
        "is_muted": mixer.isTrackMuted(i) == 1,
        "is_solo": mixer.isTrackSolo(i) == 1,
        "is_armed": mixer.isTrackArmed(i) == 1,
        "color": _int_to_color_hex(mixer.getTrackColor(i)),
    }


def _mixer_track_count():
    """Total mixer tracks including Master and hidden 'Current' (fallback 127 when absent)."""
    fn = getattr(mixer, "trackCount", None)
    count = _safe(fn) if callable(fn) else None
    if isinstance(count, int) and not isinstance(count, bool) and count >= 2:
        return count
    return 127


def _is_track_slots_enabled(tr):
    fn = getattr(mixer, "isTrackSlotsEnabled", None)
    return _bool_or_none(_safe(fn, tr)) if callable(fn) else None


def _mixer_track(value):
    """Validate a mixer track index: 0 is Master, 1..N the inserts of this project.

    FL 2026 projects can have fewer inserts than 125, and FL either raises a bare
    "Index out of range" or clamps silently (setTargetFxTrack), so check first.
    """
    tr = int(value)
    # trackCount() also counts Master and the hidden "Current" track.
    top = _mixer_track_count() - 2
    if not 0 <= tr <= top:
        raise ValueError("mixer track %d out of range (0 = Master, 1-%d are the inserts of this project)"
                         % (tr, top))
    return tr


def h_mixer_count(_):
    # trackCount() includes Master and the hidden "Current" track; FL 2025.1+
    # getTrackCount() returns only the inserts.
    result = {"count": _mixer_track_count()}
    if hasattr(mixer, "getTrackCount"):
        result["insert_count"] = _safe(mixer.getTrackCount)
    return result


def h_mixer_track_info(p):
    tr = _mixer_track(p["track"])
    info = _mx_info(tr)
    # fx slots
    slots = []
    for s in range(_slot_count(tr)):
        try:
            pid = mixer.getTrackPluginId(tr, s)
            valid = _plugin_is_valid(tr, s, False)
            slots.append({"slot": s, "plugin_id": pid, "valid": valid,
                          "name": plugins.getPluginName(tr, s, 0, False) if valid else None})
        except Exception:
            slots.append({"slot": s, "plugin_id": -1, "valid": False, "name": None})
    info["fx_slots"] = slots
    return info


def h_mixer_all_tracks(p):
    include_empty = bool(p.get("include_empty", False))
    layout = bool(p.get("layout", False))
    can_route = hasattr(mixer, "getRouteSendActive")
    top = _mixer_track_count() - 2
    out = []
    for i in range(top + 1):
        name = mixer.getTrackName(i)
        if not include_empty and (not name or name.startswith("Insert ")) and i != 0:
            continue
        info = _mx_info(i)
        if layout:
            _mx_routing_and_slots(info, top, can_route)
            send_levels = info.get("send_levels")
            if isinstance(send_levels, dict) and "0" in send_levels:
                info["master_send_level"] = send_levels["0"]
            else:
                info["master_send_level"] = (_safe(mixer.getRouteToLevel, i, 0)
                                             if 0 in (info["sends"] or []) and hasattr(mixer, "getRouteToLevel")
                                             else None)
            eq = _safe(h_mixer_get_eq, {"track": i}) or {}
            if eq.get("ok") is False or "bands" not in eq:
                # FL 2024.0 (API 33-34) lacks mixer EQ getters; treat unreadable EQ
                # as default so pristine empty inserts report customized=False.
                eq_default = True
            else:
                # A flat but retuned band is still a customized insert.
                bands = eq.get("bands") or []
                eq_default = len(bands) == 3 and all(
                    b["gain"] == 0.5 and abs((b["freq_hz"] or 0) - hz) < 1
                    and abs((b["bandwidth"] or 0) - 0.267) < 0.002
                    for b, hz in zip(bands, (90, 1500, 8000)))
            info["customized"] = (
                bool(info["slots"]) or info["slots_enabled"] is False or not eq_default
                or info["color"] != "#636C71" or abs(info["volume"] - 0.8) > 0.0001
                or any(info[key] for key in ("pan", "stereo_separation", "is_armed"))
                or any(_safe(getattr(mixer, fn), i) for fn in (
                    "isTrackRevPolarity", "isTrackSwapChannels", "isTrackMuteLock") if hasattr(mixer, fn)))
        out.append(info)
    return {"tracks": out, **({"routing_known": can_route and all(
                                  t["sends"] is not None for t in out if t["index"]),
                              "named_colors": {name: _int_to_color_hex(value)
                                               for name, value in _NAMED_COLORS.items()}} if layout else {})}


def _set_mixer_level(p, field, method):
    try:
        tr = _mixer_track(p["track"])
        setter = getattr(mixer, method)
        value = float(p[field])
        if field == "db":
            want = value
            if math.isnan(want):
                raise ValueError("db must be a number")
            top = _fader_db(1.0)
            value = 0.0 if want == float("-inf") else min(1.0, _fader_position(min(want, top)))
    except Exception as exc:
        if p.get("report_rejection") is not True:
            raise
        return {"ok": False, "not_run": True, "error": "%s: %s" % (type(exc).__name__, exc)}
    # Neither a setter exception nor a failed readback proves the control stayed put.
    setter(tr, value)
    if field == "db":
        return {"track": tr, "volume": value, "expected_db": round(_fader_db(value), 2) if value > 0 else None,
                "clamped": want > top + 0.005}
    return _mx_info(_mixer_track(tr))


def h_mixer_set_volume(p):
    return _set_mixer_level(p, "volume", "setTrackVolume")


def h_mixer_set_pan(p):
    return _set_mixer_level(p, "pan", "setTrackPan")


def h_mixer_mute(p):
    tr = _mixer_track(p["track"]); muted = p.get("muted")
    if muted is None:
        mixer.muteTrack(tr, -1)
    else:
        mixer.muteTrack(tr, 1 if muted else 0)
    return _mx_info(tr)


def h_mixer_solo(p):
    tr = _mixer_track(p["track"]); solo = p.get("solo")
    mode = int(p.get("mode", 3))
    if solo is None:
        mixer.soloTrack(tr, -1, mode)
    else:
        mixer.soloTrack(tr, 1 if solo else 0, mode)
    return _mx_info(tr)


def h_mixer_arm(p):
    tr = _mixer_track(p["track"]); armed = p.get("armed")
    # armTrack(index) is toggle-only (no value arg), so honour an explicit
    # desired state by toggling only when it differs from the current state.
    is_armed = mixer.isTrackArmed(tr) == 1
    if armed is None or bool(armed) != is_armed:
        mixer.armTrack(tr)
    return _mx_info(tr)


def h_mixer_set_name(p):
    mixer.setTrackName(_mixer_track(p["track"]), p.get("name", ""))
    return _mx_info(_mixer_track(p["track"]))


def h_mixer_set_color(p):
    mixer.setTrackColor(_mixer_track(p["track"]), _color_to_int(p["color"], strict=True))
    return _mx_info(_mixer_track(p["track"]))


def h_mixer_color_value(p):
    return {"color": _int_to_color_hex(_color_to_int(p["color"], strict=True))}


def h_mixer_set_stereo_sep(p):
    return _set_mixer_level(p, "separation", "setTrackStereoSep")


def h_mixer_set_send_level(p):
    src = _mixer_track(p["src_track"]); dst = _mixer_track(p["dst_track"]); lvl = float(p["level"])
    # ensure the route exists, then set its level
    mixer.setRouteTo(src, dst, True, False)
    if hasattr(mixer, "setRouteToLevel"):
        mixer.setRouteToLevel(src, dst, lvl)
    mixer.afterRoutingChanged()
    return {"src": src, "dst": dst,
            "level": mixer.getRouteToLevel(src, dst) if hasattr(mixer, "getRouteToLevel") else lvl}


def h_mixer_route(p):
    enabled = bool(p.get("enabled", True))
    mixer.setRouteTo(_mixer_track(p["src_track"]), _mixer_track(p["dst_track"]), enabled, False)
    mixer.afterRoutingChanged()
    return {"enabled": enabled,
            "active": mixer.getRouteSendActive(_mixer_track(p["src_track"]), _mixer_track(p["dst_track"]))
            if hasattr(mixer, "getRouteSendActive") else None}


MIXER_SLOT_COUNT = 10


def _slot_count(tr, strict=False):
    """Current FX slot capacity of mixer track `tr` (10 when mixer.getSlotCount is absent).

    FL Studio 2026.2 adds dynamic per-track FX racks (up to 25 slots) and
    `mixer.getSlotCount(index) -> int` (still reporting API version 45).
    """
    getter = getattr(mixer, "getSlotCount", None)
    if callable(getter):
        count = getter(tr) if strict else _safe(getter, tr)
        if isinstance(count, int) and not isinstance(count, bool) and count >= 0:
            return count
        if strict:
            raise ValueError("Invalid FX slot count on track %d" % tr)
    return MIXER_SLOT_COUNT


def _bool_or_none(value):
    return None if value is None else bool(value)


def _slot_event(tr, slot, name):
    """REC event of an FX slot control (REC_Plug_Mute = on/off, REC_Plug_MixLevel = dry/wet),
    or None if the MIDI constant is unavailable on this FL version."""
    offset = getattr(midi, name, None)  # FL's midi.py has both; the API stubs lack them
    if offset is None:
        return None
    return mixer.getTrackPluginId(tr, slot) + offset


def _slot_enabled(tr, slot, strict=False):
    # The slot's "mute" control is really its on/off switch: 1 = on.
    ev = _slot_event(tr, slot, "REC_Plug_Mute")
    if ev is None or not hasattr(device, "getLinkedValue"):
        return None
    if strict:
        value = device.getLinkedValue(ev)
        # getLinkedValue returns -1 for an unlinked control. It does not
        # mean bypassed and must never be persisted as a switch position.
        if not 0 <= value <= 1:
            raise ValueError("invalid FX switch value")
        return value >= 0.5
    value = _safe(device.getLinkedValue, ev)
    return None if value is None else value >= 0.5


def _slot_mix(tr, slot, strict=False):
    if hasattr(mixer, "getPluginMixLevel"):  # API 37+
        if strict:
            return float(mixer.getPluginMixLevel(tr, slot))
        value = _safe(mixer.getPluginMixLevel, tr, slot)
        if value is not None:
            return float(value)
    ev = _slot_event(tr, slot, "REC_Plug_MixLevel")
    if ev is None or not hasattr(device, "getLinkedValue"):
        return None
    if strict:
        return float(device.getLinkedValue(ev))
    value = _safe(device.getLinkedValue, ev)
    return None if value is None else float(value)


def _slot_names(tr, count=None):
    names = {}
    get_name = getattr(plugins, "getPluginName", None)
    for s in range(_slot_count(tr) if count is None else count):
        if _plugin_is_valid(tr, s, False):
            names[s] = _safe(get_name, tr, s, 0, False) if callable(get_name) else None
    return names


def _slot_index(tr, slot):
    if isinstance(slot, bool):
        raise ValueError("slot must be an integer")
    slot = int(slot)
    count = _slot_count(tr)
    if count <= 0:
        raise ValueError("mixer track %d has no FX slots" % tr)
    if not 0 <= slot < count:
        raise ValueError("slot must be 0-%d" % (count - 1))
    return slot


def _check_slot(tr, slot):
    slot = _slot_index(tr, slot)
    if not _plugin_is_valid(tr, slot, False):
        raise ValueError("FX slot %d of mixer track %d is empty" % (slot, tr))
    return slot


def h_mixer_slot_count(p):
    return {"count": _slot_count(_mixer_track(p["track"]))}


def h_mixer_fx_slots(p):
    return _fx_slots(_mixer_track(p["track"]), strict=p.get("strict") is True)


def _fx_slots(tr, strict=False):
    # A display can tolerate unavailable rows. A checkpoint or EQ fit
    # must distinguish an unreadable effect from an unoccupied slot.
    count = _slot_count(tr, strict)
    slots = []
    for s in range(count):
        try:
            pid = mixer.getTrackPluginId(tr, s)
            valid = plugins.isValid(tr, s, False) if strict else _plugin_is_valid(tr, s, False)
            if strict and valid not in (0, 1):
                raise ValueError("unknown occupancy")
            slot = {"slot": s, "plugin_id": pid, "valid": valid,
                    "name": plugins.getPluginName(tr, s, 0, False) if valid else None}
            if valid:
                if strict and (not isinstance(slot["name"], str) or not slot["name"].strip()):
                    raise ValueError("missing plugin name")
                slot["enabled"] = _slot_enabled(tr, s, strict)
                slot["mix"] = _slot_mix(tr, s, strict)
                if strict and slot["mix"] is not None and not 0 <= slot["mix"] <= 1:
                    raise ValueError("invalid FX mix")
            slots.append(slot)
        except Exception as exc:
            if strict:
                raise ValueError("Cannot checkpoint track %d slot %d: %s" % (tr, s, exc)) from exc
            slots.append({"slot": s, "plugin_id": -1, "valid": False, "name": None})
    if strict and callable(getattr(mixer, "isTrackSlotsEnabled", None)):
        enabled = mixer.isTrackSlotsEnabled(tr)
        if enabled not in (0, 1):
            raise ValueError("Unknown FX rack state on track %d" % tr)
        enabled = bool(enabled)
    else:
        enabled = _is_track_slots_enabled(tr)
    return {"slot_count": count, "slots": slots, "slots_enabled": enabled}


def h_mixer_set_slot(p):
    """Turn one FX slot on or off and/or set its Mix (dry/wet) knob, 0..1."""
    tr = _mixer_track(p["track"])
    slot = _check_slot(tr, p["slot"])
    if "expected_name" in p and plugins.getPluginName(tr, slot, 0, False) != p["expected_name"]:
        raise ValueError("FX changed before restore on track %d slot %d" % (tr, slot))
    enabled = p.get("enabled")
    mix = p.get("mix")
    mute_ev = None
    if enabled is not None:
        mute_ev = _slot_event(tr, slot, "REC_Plug_Mute")
        if mute_ev is None:
            return _unsupported(
                "FX slot bypass (midi.REC_Plug_Mute)",
                "an FL Studio build exposing midi.REC_Plug_Mute",
            )
    mix_ev = None
    if mix is not None:
        mix = min(1.0, max(0.0, float(mix)))
        if not hasattr(mixer, "setPluginMixLevel"):  # API 37+
            mix_ev = _slot_event(tr, slot, "REC_Plug_MixLevel")
            if mix_ev is None:
                return _unsupported(
                    "FX slot mix level (mixer.setPluginMixLevel / midi.REC_Plug_MixLevel)",
                    "FL Studio 2024.2+ (API 37+) or midi.REC_Plug_MixLevel",
                )
    if mute_ev is not None or mix_ev is not None:
        flags = (
            getattr(midi, "REC_Control", 2)
            | getattr(midi, "REC_UpdateValue", 1)
            | getattr(midi, "REC_UpdateControl", 16)
        )
        from_midi_max = getattr(midi, "FromMIDI_Max", 65536)
        if mute_ev is not None:
            general.processRECEvent(mute_ev, from_midi_max if enabled else 0, flags)
        if mix_ev is not None:
            general.processRECEvent(mix_ev, int(round(mix * from_midi_max)), flags)
    if mix is not None and hasattr(mixer, "setPluginMixLevel"):
        mixer.setPluginMixLevel(tr, slot, mix)
    # FL applies new slot values after this callback returns, so a read here
    # could show the old ones: report the values that were set.
    return {"track": tr, "slot": slot, "name": plugins.getPluginName(tr, slot, 0, False),
            "enabled": _slot_enabled(tr, slot) if enabled is None else bool(enabled),
            "mix": _slot_mix(tr, slot) if mix is None else mix}


def h_mixer_set_slot_mix(p):
    """Set just the dry/wet level, leaving the slot's on/off switch alone."""
    if p.get("mix") is None:
        raise ValueError("mix is required")
    return h_mixer_set_slot({"track": p["track"], "slot": p["slot"], "mix": p["mix"]})


def h_mixer_set_slots_enabled(p):
    """The track's "enable effects slots" switch, which bypasses all FX slots at once."""
    tr = _mixer_track(p["track"])
    if not hasattr(mixer, "enableTrackSlots"):
        return _unsupported("Toggling mixer FX slots (mixer.enableTrackSlots)", "FL Studio 2024+ (API 33+)")
    enabled = bool(p.get("enabled", True))
    mixer.enableTrackSlots(tr, enabled)
    return {"track": tr, "slots_enabled": enabled}


def _fl_data_system_dir(p):
    """FL's Data/System folder: launchAudioEditor takes presets relative to it."""
    # midi.py lives in <FL Studio>/Shared/Python/Lib of the FL that runs this
    # script. Split the path as a string: the sandbox has no os.stat, so no
    # isdir() probing. The server's fl_dir (from the registry, which every
    # installed FL version shares) is only the fallback.
    midi_file = getattr(midi, "__file__", None)
    parts = os.path.abspath(midi_file).replace("\\", "/").split("/") if midi_file else []
    if "Shared" in parts:
        root = "/".join(parts[:len(parts) - 1 - parts[::-1].index("Shared")])
    else:
        root = p.get("fl_dir")
    return os.path.join(root, "Data", "System") if root else None


def h_mixer_load_effect(p):
    """Load a plugin preset (.fst, e.g. from FL's Plugin database) into the next free FX slot.

    The scripting API has no "load plugin" call, but the audio editor launcher
    (which the Mackie script uses to put Edison on a track) loads any .fst preset
    into the track's next free slot, given a path relative to FL's Data/System.
    """
    tr = _mixer_track(p["track"])
    if not hasattr(ui, "launchAudioEditor"):
        return _unsupported("Loading mixer effects (ui.launchAudioEditor)", "FL Studio 20.9+ (API 19+)")
    preset = str(p.get("preset") or "")
    if not preset.lower().endswith(".fst") or not os.path.isabs(preset):
        raise ValueError("preset must be an absolute path to an .fst file")
    count = _slot_count(tr)
    if count <= 0:
        raise ValueError("mixer track %d has no FX slots" % tr)
    before = _slot_names(tr, count)
    if len(before) >= count:
        raise ValueError("all %d FX slots of mixer track %d are full" % (count, tr))
    data_system = _fl_data_system_dir(p)
    if not data_system:
        return {"ok": False, "error": "FL Studio's install folder is unknown",
                "hint": "pass fl_dir, the folder that contains FL's Data and Shared folders"}
    try:
        relative = os.path.relpath(preset, data_system)
    except ValueError:
        # FL only takes a path relative to Data/System, and none reaches another
        # drive. The server copies the preset to FL's drive and asks again.
        return {"ok": False, "track": tr, "other_drive": True, "data_system": data_system,
                "error": "the preset is on another drive than FL Studio",
                "hint": "copy the .fst to the drive FL Studio is installed on"}
    ui.launchAudioEditor(False, "", tr, relative, "")
    after = _slot_names(tr)
    loaded = [{"slot": s, "name": name} for s, name in sorted(after.items())
              if s not in before or before[s] != name]
    if not loaded:
        return {"ok": False, "track": tr, "error": "FL Studio did not load %s" % preset,
                "hint": "check that the .fst file exists and loads when dragged onto the mixer track"}
    return {"ok": True, "track": tr, "track_name": mixer.getTrackName(tr), "loaded": loaded}


def h_mixer_peaks(p):
    """Current output peaks (linear, 1.0 = 0 dBFS) of one or all mixer tracks."""
    left_mode = getattr(midi, "PEAK_L", 0)
    right_mode = getattr(midi, "PEAK_R", 1)
    if p.get("track") is not None:
        tracks = [_mixer_track(p["track"])]
    else:
        tracks = range(_mixer_track_count() - 1)
    out = []
    for tr in tracks:
        left = float(mixer.getTrackPeaks(tr, left_mode))
        right = float(mixer.getTrackPeaks(tr, right_mode))
        if p.get("track") is None and not p.get("include_silent") and max(left, right) <= 0:
            continue
        out.append({"track": tr, "name": mixer.getTrackName(tr), "left": left, "right": right})
    return {"tracks": out, "playing": bool(_safe(transport.isPlaying))}


# FL's fader law, which fits FL 26.1.7's dB readout within 0.001 dB: the linear gain is
# (e^(kv) - 1) / (e^(0.8k) - 1) with k = 2.9974 for a fader position v in 0..1,
# so 0.8 is 0 dB and 1.0 is about +5.6 dB.
_FADER_CURVE = 2.9974
_FADER_UNITY = 0.8


def _fader_db(v):
    unity = math.exp(_FADER_CURVE * _FADER_UNITY) - 1.0
    gain = (math.exp(_FADER_CURVE * v) - 1.0) / unity
    return 20.0 * math.log10(gain) if gain > 0 else float("-inf")


def _fader_position(db):
    unity = math.exp(_FADER_CURVE * _FADER_UNITY) - 1.0
    return math.log(1.0 + (10.0 ** (db / 20.0)) * unity) / _FADER_CURVE


def h_mixer_set_volume_db(p):
    """Set a fader to a level in dB. FL's dB readback lags within a callback, so the
    position comes from the fader law and the server reads the result back."""
    return _set_mixer_level(p, "db", "setTrackVolume")


def _mx_routing_and_slots(info, top, can_route):
    tr = info["index"]
    info["sends"] = None
    if can_route and tr:
        sends = []
        for dst in range(top + 1):
            if dst == tr:
                continue
            active = _safe(mixer.getRouteSendActive, tr, dst)
            if active is None:
                break
            if active:
                sends.append(dst)
        else:
            info["sends"] = sends
            if hasattr(mixer, "getRouteToLevel"):
                info["send_levels"] = {str(dst): _safe(mixer.getRouteToLevel, tr, dst) for dst in sends}
    info["slots"] = [{"slot": s, "name": name, "enabled": _slot_enabled(tr, s)}
                     for s, name in sorted(_slot_names(tr).items())]
    info["slots_enabled"] = _is_track_slots_enabled(tr)


def _mx_eq_summary(tr):
    if not all(hasattr(mixer, fn) for fn in ("getEqGain", "getEqFrequency")):
        return None
    bands = []
    for b in range(3):
        gain = _safe(mixer.getEqGain, tr, b, 1)
        freq = _safe(mixer.getEqFrequency, tr, b, 1)
        if gain is None or freq is None or not math.isfinite(gain) or not math.isfinite(freq):
            return None
        bands.append({"band": b, "gain_db": gain, "freq_hz": freq})
    return bands


def h_mixer_snapshot(p):
    """Everything a mix review needs, in one callback: every track's fader, peaks, sends and
    FX slots, plus which insert each channel feeds."""
    top = _mixer_track_count() - 2
    left_mode = getattr(midi, "PEAK_L", 0)
    right_mode = getattr(midi, "PEAK_R", 1)
    can_route = hasattr(mixer, "getRouteSendActive")
    tracks = []
    for tr in range(top + 1):
        info = _mx_info(tr)
        info["peak"] = max(float(_safe(mixer.getTrackPeaks, tr, left_mode) or 0.0),
                           float(_safe(mixer.getTrackPeaks, tr, right_mode) or 0.0))
        _mx_routing_and_slots(info, top, can_route)
        eq = _mx_eq_summary(tr)
        if eq is not None:
            info["eq"] = eq
        tracks.append(info)
    chans = []
    for i in range(channels.channelCount(True)):
        chans.append({"index": i, "name": _safe(channels.getChannelName, i, True),
                      "fx_track": _safe(channels.getTargetFxTrack, i, True),
                      "muted": bool(_safe(channels.isChannelMuted, i, True))})
    return {"tracks": tracks, "channels": chans, "playing": bool(_safe(transport.isPlaying)),
            "routing_known": can_route and all(t["sends"] is not None for t in tracks if t["index"])}


def _recovery_controls(tr, fields, slot):
    """Partial read for automatic rollback only. Never used to save or verify a checkpoint."""
    state = {"index": tr, "eq": {}, "routes": None, "slots": {}}
    for field, getter in (("volume", "getTrackVolume"), ("pan", "getTrackPan"),
                          ("stereo_separation", "getTrackStereoSep")):
        if field in fields:
            state[field] = getattr(mixer, getter)(tr)
    if any(field.startswith("eq.") for field in fields):
        state["eq"] = {str(b["band"]): {key: b[key] for key in ("gain", "frequency", "bandwidth")}
                       for b in h_mixer_get_eq({"track": tr}).get("bands", [])
                       if "eq.%d" % b["band"] in fields}
    if slot is not None:
        # A failed limiter identity check must not prevent independent fader recovery.
        try:
            if not 0 <= slot < _slot_count(tr, strict=True) or plugins.isValid(tr, slot, False) != 1:
                raise ValueError("Master limiter slot no longer occupied")
            name = plugins.getPluginName(tr, slot, 0, False)
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Missing Master limiter name")
            state["slots"][str(slot)] = {"name": name, "enabled": None, "mix": None}
        except Exception as exc:
            state["recovery_error"] = "Cannot check Master limiter slot: %s" % exc
    return state


def h_mixer_checkpoint_track(p):
    tr = _mixer_track(p["track"])
    if "recovery_fields" in p:
        return _recovery_controls(tr, p["recovery_fields"], p.get("recovery_slot"))
    state = _mx_info(tr)
    if state["volume_db"] is not None and not math.isfinite(state["volume_db"]):
        state["volume_db"] = None
    fx = _fx_slots(tr, strict=True)
    state["slots_enabled"] = fx["slots_enabled"]
    state["slots"] = {str(s["slot"]): {"name": s["name"], "enabled": s["enabled"], "mix": s["mix"]}
                      for s in fx["slots"] if s["valid"]}
    state["eq"] = {str(b["band"]): {key: b[key] for key in ("gain", "frequency", "bandwidth")}
                   for b in h_mixer_get_eq({"track": tr}).get("bands", [])}
    state["routes"] = None
    if hasattr(mixer, "getRouteSendActive") and tr:
        state["routes"] = {str(dst): (mixer.getRouteToLevel(tr, dst) if hasattr(mixer, "getRouteToLevel")
                                      else None) for dst in range(_mixer_track_count() - 1)
                           if dst != tr and mixer.getRouteSendActive(tr, dst)}
    return state


def h_mixer_select(p):
    mixer.setActiveTrack(_mixer_track(p["track"]))
    return {"selected": _mixer_track(p["track"])}


def _missing_eq_reader():
    return next((name for name in ("getEqGain", "getEqFrequency", "getEqBandwidth")
                 if not hasattr(mixer, name)), None)


def h_mixer_get_eq(p):
    missing = _missing_eq_reader()
    if missing:
        return _unsupported("Reading mixer EQ", "mixer." + missing)
    tr = _mixer_track(p["track"])
    band_count = mixer.getEqBandCount() if hasattr(mixer, "getEqBandCount") else 3
    bands = []
    for b in range(band_count):
        bands.append({
            "band": b,
            "gain": _safe(mixer.getEqGain, tr, b),
            "gain_db": _safe(mixer.getEqGain, tr, b, 1),
            "freq_hz": _safe(mixer.getEqFrequency, tr, b, 1),
            "frequency": _safe(mixer.getEqFrequency, tr, b),
            "bandwidth": _safe(mixer.getEqBandwidth, tr, b),
        })
    return {"bands": bands, "band_count": band_count}


def _eq_freq_position(hz):
    """Exact inverse of FL Studio's built-in mixer EQ frequency law:
    f(x) = 10 + 159.9 * (101**x - 1) over x in [0, 1] -> [10 Hz, 16000 Hz].
    Verified on FL Studio 26.2 [build 5858] to within 0.0002 Hz across 10..16000 Hz."""
    hz = max(10.0, min(16000.0, float(hz)))
    return math.log(1.0 + (hz - 10.0) / 159.9) / math.log(101.0)


def _lagged_eq_frequency():
    # 26.2.0 still reports API 45, like 26.1.7 with synchronous readback.
    api = _safe(lambda: general.getVersion())
    if isinstance(api, int) and api >= 46:
        return True
    version = _safe(lambda: ui.getVersion())
    match = re.search(r"(?<!\d)26\.(\d+)", version) if isinstance(version, str) else None
    return bool(match and int(match.group(1)) >= 2)


def _prepare_eq_band(p):
    """Only read here. Recovery relies on knowing whether FL saw a setter."""
    tr = _mixer_track(p["track"])
    band = int(p["band"])
    missing = _missing_eq_reader()
    if missing:
        return _unsupported("Reading mixer EQ", "mixer." + missing)
    band_count = mixer.getEqBandCount() if hasattr(mixer, "getEqBandCount") else 3
    if not 0 <= band < (band_count or 3):
        raise ValueError("EQ band out of range")
    if p.get("gain_db") is not None and p.get("gain") is not None:
        raise ValueError("Supply only one of gain and gain_db")
    if p.get("freq_hz") is not None and p.get("frequency") is not None:
        raise ValueError("Supply only one of frequency and freq_hz")
    for field in ("gain", "gain_db", "frequency", "freq_hz", "bandwidth"):
        if p.get(field) is not None and not math.isfinite(float(p[field])):
            raise ValueError("%s must be a finite number" % field)
    if p.get("freq_hz") is not None and float(p["freq_hz"]) <= 0:
        raise ValueError("freq_hz must be positive")
    for field, setter in (("gain", "setEqGain"), ("gain_db", "setEqGain"),
                          ("frequency", "setEqFrequency"), ("freq_hz", "setEqFrequency"),
                          ("bandwidth", "setEqBandwidth")):
        if p.get(field) is not None and not hasattr(mixer, setter):
            return _unsupported("Writing mixer EQ", "mixer." + setter)
    lagged = p.get("freq_hz") is not None and _lagged_eq_frequency()
    original_freq = None
    if lagged:
        # A partial refresh during bisection can leave FL at 10 or 16000 Hz.
        # The server reads the applied result on the next callback.
        try:
            hz = mixer.getEqFrequency(tr, band, 1)
        except TypeError:
            hz = None
        if hz is None:
            return _unsupported("Setting mixer EQ in Hz", "mixer.getEqFrequency(track, band, 1)")
    elif p.get("freq_hz") is not None:
        original_freq = mixer.getEqFrequency(tr, band)
    return tr, band, lagged, original_freq


def h_mixer_set_eq_band(p):
    report = p.get("report_rejection") is True
    try:
        prepared = _prepare_eq_band(p)
    except Exception as exc:
        if not report:
            raise
        return {"ok": False, "not_run": True, "error": "%s: %s" % (type(exc).__name__, exc)}
    if isinstance(prepared, dict):
        return dict(prepared, not_run=True) if report else prepared
    # Even a failed synchronous probe may have already moved the knob.
    tr, band, lagged, original_freq = prepared
    if lagged:
        mixer.setEqFrequency(tr, band, _eq_freq_position(p["freq_hz"]))
    elif p.get("freq_hz") is not None:

        def frequency_at(value):
            mixer.setEqFrequency(tr, band, value)
            try:
                return mixer.getEqFrequency(tr, band, 1)
            except TypeError:
                return None

        low = frequency_at(0.0)
        high = frequency_at(1.0)
        if low is None or high is None:
            mixer.setEqFrequency(tr, band, original_freq)
            return _unsupported("Setting mixer EQ in Hz", "mixer.getEqFrequency(track, band, 1)")
        if abs(high - low) > 1e-6:
            found = _bisect_control(frequency_at, float(p["freq_hz"]))
            if found is None:
                mixer.setEqFrequency(tr, band, original_freq)
                return _unsupported("Setting mixer EQ in Hz", "mixer.getEqFrequency(track, band, 1)")
            mixer.setEqFrequency(tr, band, found[0])
        else:
            # Keep the fallback for a host without a recognizable version.
            mixer.setEqFrequency(tr, band, _eq_freq_position(p["freq_hz"]))
    elif p.get("frequency") is not None:
        mixer.setEqFrequency(tr, band, float(p["frequency"]))
    if p.get("gain_db") is not None:
        mixer.setEqGain(tr, band, max(0., min(1., (float(p["gain_db"]) + 18.) / 36.)))
    elif p.get("gain") is not None:
        mixer.setEqGain(tr, band, float(p["gain"]))
    if p.get("bandwidth") is not None:
        mixer.setEqBandwidth(tr, band, max(0., min(1., float(p["bandwidth"]))))
    return h_mixer_get_eq({"track": tr})


def h_mixer_link_channel(p):
    """Link a 0-based global channel to a mixer track.

    Routes via `_set_target_fx_track(ch, tr)` (global channel index) rather than
    `mixer.linkChannelToTrack`, which is group-relative in FL Studio. Accepts both
    `select` (focusing `tr` in the Mixer) and legacy `mode` cleanly.
    """
    ch = int(p["channel"])
    tr = _mixer_track(p["track"])
    ch_count = channels.channelCount(True)
    if not 0 <= ch < ch_count:
        raise ValueError(
            "channel index %d out of range (0-%d)" % (ch, ch_count - 1)
            if ch_count > 0
            else "channel index %d out of range (no channels)" % ch
        )
    _set_target_fx_track(ch, tr)
    select = bool(p.get("select", False))
    if select and hasattr(mixer, "setActiveTrack"):
        _safe(mixer.setActiveTrack, tr)
    out = {"channel": ch, "track": tr, "selected": select}
    if p.get("mode") is not None:
        out["mode"] = str(p["mode"])
    return out


# ---- plugins ---------------------------------------------------------------

def _resolve_plugin_loc(p):
    # plugins.* API: (index, slot, useGlobalIndex)
    slot = p.get("slot", -1)
    if p.get("location", "channel") == "channel":
        return int(p["index"]), int(slot), True
    tr = _mixer_track(p["index"])
    return tr, _slot_index(tr, slot), False


def _plugin_target(p):
    """(index, slot, useGlobal) of a loaded plugin, or (None, structured error)."""
    idx, slot, ug = _resolve_plugin_loc(p)
    if _plugin_is_valid(idx, slot, ug):
        return (idx, slot, ug), None
    where = ("channel %d" % idx) if ug else ("mixer track %d slot %d" % (idx, slot))
    return None, {"ok": False, "error": "no plugin at " + where,
                  "hint": "Samplers and audio clips have no plugin parameters. "
                          "channel_info reports type 2 for plugin channels; "
                          "plugin_list_mixer_track lists a mixer track's effect slots."}


def _param_value_string(param, idx, slot, ug):
    """plugins.getParamValueString. The stubs and older FL take (param, index, slot,
    pickupMode, useGlobalIndex); FL 26.1.7 takes at most 4 arguments and raises
    TypeError for 5. Try 5 first: 4 arguments on an older FL would silently pass
    useGlobalIndex as pickupMode."""
    if not hasattr(plugins, "getParamValueString"):
        return None
    try:
        return plugins.getParamValueString(param, idx, slot, 0, ug)
    except TypeError:
        return plugins.getParamValueString(param, idx, slot, ug)


# --- real-unit values: "-6 dB", "2.5 kHz", "120 ms", "30%" ---------------------

_AMOUNT_RE = re.compile(r"([-+]?(?:inf|∞|\d+(?:\.\d*)?|\.\d+))\s*([a-z%]*)")
_RATIO_RE = re.compile(r"^\s*(\d+(?:\.\d*)?|\.\d+)\s*:\s*(\d+(?:\.\d*)?|\.\d+)\s*$")
_PARAM_UNIT_RE = re.compile(r"[\[(]\s*([a-z%]+)\s*[\])]\s*$", re.I)
_UNIT_BASE = {"khz": ("hz", 1000.0), "hz": ("hz", 1.0), "ms": ("s", 0.001), "s": ("s", 1.0),
              "sec": ("s", 1.0), "secs": ("s", 1.0), "seconds": ("s", 1.0),
              "db": ("db", 1.0), "dbfs": ("db", 1.0), "%": ("%", 1.0), "st": ("st", 1.0),
              "semitones": ("st", 1.0), "cents": ("cents", 1.0), "ct": ("cents", 1.0)}


def _parse_amount(text):
    """'-6.0 dB' -> (-6.0, 'db'), '2.5 kHz' -> (2500.0, 'hz'), '120 ms' -> (0.12, 's'),
    '1:4' -> (0.25, 'ratio'), '4:1' -> (4.0, 'ratio'), '-inf dB' -> (-inf, 'db').
    Units FL shows that aren't listed keep their own name.
    None when the text has no number (e.g. "Off") or a zero-denominator ratio."""
    if text is None:
        return None
    s = str(text).strip().lower().replace("−", "-").replace(",", ".")
    ratio = _RATIO_RE.fullmatch(s)
    if ratio:
        left, right = map(float, ratio.groups())
        return (left / right, "ratio") if right else None
    m = _AMOUNT_RE.search(s)
    if not m:
        return None
    num, unit = m.group(1), m.group(2)
    if "inf" in num or "∞" in num:
        value = float("-inf") if num.startswith("-") else float("inf")
    else:
        value = float(num)
    base, scale = _UNIT_BASE.get(unit, (unit, 1.0))
    return value * scale, base


def _param_display_unit(pid, idx, slot, ug):
    name = _safe(plugins.getParamName, pid, idx, slot, ug)
    if not isinstance(name, str):
        return ""
    match = _PARAM_UNIT_RE.search(name)
    if match:
        return match.group(1).lower()
    return "ratio" if re.search(r"\bratio\b", name, re.IGNORECASE) else ""


def _param_amount(text, unit, display_unit=""):
    # Fruity Limiter displays expansion as 1:X and compression as X:1.
    if unit == "ratio":
        ratio = _RATIO_RE.fullmatch(str(text).replace(",", "."))
        if ratio:
            left, right = map(float, ratio.groups())
            return left / right if right else None
    amount = _parse_amount(text)
    if amount is None:
        return None
    value, actual_unit = amount
    if not unit or actual_unit == unit or (unit == "ratio" and actual_unit == "x"):
        return value
    if not actual_unit and _AMOUNT_RE.fullmatch(str(text).strip().lower().replace("−", "-").replace(",", ".")):
        base, scale = _UNIT_BASE.get(display_unit, (display_unit, 1.0))
        if base == unit:
            return value * scale
    return None


def _bisect_control(probe, want, steps=40):
    """Find the normalized 0..1 value whose reading (probe(v) -> float or None) is closest
    to `want`, assuming the reading moves monotonically with v. Returns (value, reading, clamped)."""
    low, high = probe(0.0), probe(1.0)
    if low is None or high is None:
        return None
    ascending = high >= low
    if (want <= low) == ascending or want == low:
        return 0.0, low, want != low
    if (want >= high) == ascending or want == high:
        return 1.0, high, want != high
    lo, hi = 0.0, 1.0
    for _ in range(steps):
        mid = (lo + hi) / 2.0
        reading = probe(mid)
        if reading is None:
            break
        if (reading < want) == ascending:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-7:
            break
    best = min((lo, hi), key=lambda v: abs((probe(v) or 0.0) - want))
    return best, probe(best), False


def _close_enough(got, want, unit=""):
    # Display values quantize by plugin and unit. In seconds a 0.05 absolute
    # tolerance would accept a 0 ms attack in place of a 50 ms one.
    absolute = {"s": 0.003, "%": 0.51, "ratio": 0.051}.get(unit, 0.05)
    return got is not None and abs(got - want) <= max(absolute, abs(want) * 0.01)


def h_plugins_fpc_pads(p):
    index = int(p["index"])
    if not 0 <= index < channels.channelCount(True):
        raise ValueError("Channel index out of range")
    fields = ("PAD_Count", "PAD_Semitone", "PAD_Color", "PAD_Empty", "PAD_Muted")
    if not hasattr(plugins, "getPadInfo") or not all(hasattr(midi, k) for k in fields):
        return _unsupported("Reading drum pads", "plugins.getPadInfo and PAD_* constants")
    try:
        count = plugins.getPadInfo(index, -1, midi.PAD_Count, 0, True) if _plugin_is_valid(index, -1, True) else 0
    except RuntimeError:
        count = 0  # Some FL generators reject pad queries.
    if count <= 0:
        return {"ok": False, "error": "Channel has no supported drum pads",
                "hint": "Choose the global index of an FPC channel."}
    pads = []
    for pad in range(count):
        def read(option):
            return plugins.getPadInfo(index, -1, option, pad, True)
        pads.append({"pad": pad, "semitone": read(midi.PAD_Semitone),
                     "color": _int_to_color_hex(read(midi.PAD_Color)),
                     "empty": bool(read(midi.PAD_Empty)), "muted": bool(read(midi.PAD_Muted))})
    return {"index": index, "count": count, "pads": pads}


def h_plugins_is_valid(p):
    idx, slot, ug = _resolve_plugin_loc(p)
    return {"valid": _plugin_is_valid(idx, slot, ug)}


def h_plugins_name(p):
    target, error = _plugin_target(p)
    if error:
        return error
    idx, slot, ug = target
    return {"name": plugins.getPluginName(idx, slot, 0, ug)}


def h_plugins_param_count(p):
    target, error = _plugin_target(p)
    if error:
        return error
    idx, slot, ug = target
    return {"count": plugins.getParamCount(idx, slot, ug)}


def _normalized_param(value, pid, idx, slot, ug, written=False):
    # A plugin may expose a working control but throw while formatting one
    # particular position. Its numeric value is still needed for rollback.
    result = {"value": value}
    try:
        result["value_string"] = _param_value_string(pid, idx, slot, ug)
    except Exception as exc:
        result["value_string"] = None
        result["warning"] = "Parameter %d %s, display unavailable (%s: %s)" % (
            pid, "set" if written else "read", type(exc).__name__, exc)
    return result


def h_plugins_params(p):
    target, error = _plugin_target(p)
    if error:
        return error
    idx, slot, ug = target
    limit = int(p.get("limit", 128))
    offset = int(p.get("offset", 0))
    # Recovery needs every address but only the values it is about to
    # reset. A broken getter on a different control must not erase its
    # readable label. Default captures and final verification read it all.
    required = p.get("value_indices")
    if required is not None:
        if (not isinstance(required, list) or len(required) > 128
                or any(type(i) is not int or not offset <= i < offset + limit for i in required)):
            raise ValueError("Expected up to 128 parameter indices within this page")
        required = set(required)
    n = plugins.getParamCount(idx, slot, ug)
    out = []
    for i in range(offset, min(offset + limit, n)):
        try:
            name = plugins.getParamName(i, idx, slot, ug)
            if required is not None and i not in required:
                out.append({"idx": i, "name": name})
                continue
            value = plugins.getParamValue(i, idx, slot, ug)
        except Exception as e:
            out.append({"idx": i, "error": "%s: %s" % (type(e).__name__, e)})
        else:
            out.append({"idx": i, "name": name, **_normalized_param(value, i, idx, slot, ug)})
    return {"total": n, "params": out}


def h_plugins_get_param(p):
    target, error = _plugin_target(p)
    if error:
        return error
    idx, slot, ug = target
    pid = int(p["param"])
    _check_param_target(p, pid, idx, slot, ug, operation="reading")
    value = plugins.getParamValue(pid, idx, slot, ug)
    if p.get("target") is None:
        return _normalized_param(value, pid, idx, slot, ug)
    # Verification in real units requires the display, unlike a numeric read.
    result = {"value": value, "value_string": _param_value_string(pid, idx, slot, ug)}
    target = _parse_amount(p["target"])
    if target is None:
        raise ValueError("Expected a numeric parameter target with optional units")
    reading = _param_amount(result["value_string"], target[1], _param_display_unit(pid, idx, slot, ug))
    result["verified"] = _close_enough(reading, *target)
    return result


def _check_param_target(p, pid, idx, slot, ug, operation="writing"):
    # FL's UI can replace an effect after the last server read, even during
    # a real-unit search. Never restore a probe onto a different control.
    if "expected_name" in p:
        if plugins.getPluginName(idx, slot, 0, ug).strip() != p["expected_name"].strip():
            raise ValueError("Plugin changed before %s parameter %d" % (operation, pid))
        if "expected_count" in p and plugins.getParamCount(idx, slot, ug) != p["expected_count"]:
            raise ValueError("Plugin parameter count changed before %s parameter %d" % (operation, pid))
        if "expected_label" in p and plugins.getParamName(pid, idx, slot, ug).strip() != p["expected_label"].strip():
            raise ValueError("Plugin layout changed before %s parameter %d" % (operation, pid))


def h_plugins_set_param(p):
    # Only the read-only preflight can certify that a compensating write
    # would be the first edit. A setter can change FL and then raise.
    report = p.get("report_rejection") is True
    try:
        target, error = _plugin_target(p)
        if error:
            return dict(error, not_run=True) if report else error
        idx, slot, ug = target
        pid = int(p["param"]); v = float(p["value"])
        _check_param_target(p, pid, idx, slot, ug)
    except Exception as exc:
        if not report:
            raise
        return {"ok": False, "not_run": True, "error": "%s: %s" % (type(exc).__name__, exc)}
    # setParamValue(value, paramIndex, index, slotIndex, pickupMode, useGlobalIndex)
    # — pickupMode comes BEFORE useGlobalIndex; keep pickup off (0).
    plugins.setParamValue(v, pid, idx, slot, 0, ug)
    # Mixer effects report the old getParamValue until the next callback, while
    # the value string is already current (FL 26.1.7), so echo the value set.
    return _normalized_param(v, pid, idx, slot, ug, written=True)


def h_plugins_set_param_value(p):
    """Set a parameter to a real-unit value ("-6 dB", "2.5 kHz", "30%") by searching the
    normalized value whose display text matches. FL's display string updates inside the
    callback, so the whole search runs in this one call."""
    attempted = [False]
    report = p.get("report_rejection") is True
    try:
        result = _set_param_value(p, attempted)
    except Exception as exc:
        if attempted[0] or not report:
            raise
        return {"ok": False, "not_run": True, "error": "%s: %s" % (type(exc).__name__, exc)}
    if report and not attempted[0] and result.get("ok") is False:
        return dict(result, not_run=True)
    return result


def _set_param_value(p, attempted):
    target, error = _plugin_target(p)
    if error:
        return error
    if not hasattr(plugins, "getParamValueString"):
        return _unsupported(
            "Setting plugin parameters by display value (plugins.getParamValueString)",
            "an FL Studio build exposing plugins.getParamValueString",
        )
    idx, slot, ug = target
    pid = int(p["param"])
    want = _parse_amount(p.get("target"))
    if want is None or want[0] in (float("inf"), float("-inf")):
        raise ValueError("target must be a number with an optional unit, e.g. '-6 dB', '2.5 kHz', "
                         "'120 ms' or '30%%' (got %r)" % (p.get("target"),))
    if "expected_name" not in p:
        # Direct real-unit calls have no earlier mapping. Pin the address
        # observed here for the lifetime of the search and any recovery.
        p = dict(p, expected_name=plugins.getPluginName(idx, slot, 0, ug),
                 expected_count=plugins.getParamCount(idx, slot, ug),
                 expected_label=plugins.getParamName(pid, idx, slot, ug))
    else:
        _check_param_target(p, pid, idx, slot, ug)
    original = plugins.getParamValue(pid, idx, slot, ug)
    if type(original) not in (int, float) or not 0 <= original <= 1:
        raise ValueError("Cannot safely restore the original value of parameter %d" % pid)
    display_unit = _param_display_unit(pid, idx, slot, ug)
    current_display = _param_value_string(pid, idx, slot, ug)
    current_amount = _parse_amount(current_display)
    if (want[1] and current_amount is not None and not current_amount[1]
            and _param_amount(current_display, want[1], display_unit) is None):
        return {"ok": False, "error": f"Parameter display {current_display!r} has no compatible unit for {p['target']!r}.",
                "hint": "Use a parameter with a recognized unit or set a normalized value with plugin_set_param."}
    shown = {}

    def write(v):
        _check_param_target(p, pid, idx, slot, ug)
        attempted[0] = True
        plugins.setParamValue(v, pid, idx, slot, 0, ug)

    def read(v):
        write(v)
        text = _param_value_string(pid, idx, slot, ug)
        shown[v] = text
        reading = _param_amount(text, want[1], display_unit)
        if reading is None and v not in (0., 1.):
            raise ValueError("Unreadable parameter display during search: %r" % text)
        return reading

    def restore(reason):
        try:
            write(original)
        except Exception as rollback:
            raise ValueError("%s. Parameter %d restore failed (%s). Check the plugin and undo if needed."
                             % (reason, pid, rollback)) from rollback

    try:
        found = _bisect_control(read, want[0])
        if found is not None and (shown[0.] != shown[1.] or _close_enough(found[1], *want)):
            value, _, clamped = found
            reading = read(value)
            _check_param_target(p, pid, idx, slot, ug)
            if reading is None:
                raise ValueError("Unreadable final parameter display")
            return {"value": value, "value_string": shown[value],
                    "target": p.get("target"), "clamped": clamped,
                    "verified": _close_enough(reading, *want),
                    "range": [shown[0.], shown[1.]]}
    except Exception as exc:
        if attempted[0]:
            restore(exc)
        raise
    reason = "parameter shows %r and %r at its ends, not a number in %r" % (
        shown.get(0.0), shown.get(1.0), want[1] or "any unit")
    restore(reason)
    return {"ok": False, "error": reason,
            "hint": "Read it with plugin_get_param and set a normalized value with plugin_set_param."}


def h_plugins_find_param(p):
    target, error = _plugin_target(p)
    if error:
        return error
    idx, slot, ug = target
    needle = (p.get("name_contains") or "").lower()
    n = plugins.getParamCount(idx, slot, ug)
    hits = []
    for i in range(n):
        try:
            nm = plugins.getParamName(i, idx, slot, ug)
            if needle in nm.lower():
                hits.append({"idx": i, "name": nm,
                             "value": plugins.getParamValue(i, idx, slot, ug)})
        except Exception:
            pass
    if p.get("include_count"):
        return {"matches": hits, "total": n}
    return {"matches": hits}


def h_plugins_preset_count(p):
    target, error = _plugin_target(p)
    if error:
        return error
    idx, slot, ug = target
    return {"count": plugins.getPresetCount(idx, slot, ug)}


def h_plugins_next_preset(p):
    target, error = _plugin_target(p)
    if error:
        return error
    idx, slot, ug = target
    plugins.nextPreset(idx, slot, ug)
    return {"ok": True}


def h_plugins_prev_preset(p):
    target, error = _plugin_target(p)
    if error:
        return error
    idx, slot, ug = target
    plugins.prevPreset(idx, slot, ug)
    return {"ok": True}


def h_plugins_set_preset(p):
    idx, slot, ug = _resolve_plugin_loc(p)
    preset = int(p["preset"])
    if not hasattr(plugins, "setPreset"):
        return {"ok": False,
                "error": "plugins.setPreset is not exposed by FL's Python API; "
                         "step presets with plugin_next_preset / plugin_prev_preset."}
    plugins.setPreset(preset, idx, slot, ug)
    return {"ok": True, "preset": preset}


def h_plugins_show_editor(p):
    location = p.get("location", "channel")
    idx, slot, ug = _resolve_plugin_loc(p)
    show = p.get("show")
    if location == "mixer":
        if not _plugin_is_valid(idx, slot, False):
            return {"ok": False, "error": "no plugin at mixer track %d slot %d" % (idx, slot),
                    "hint": "Use plugin_list_mixer_track to list loaded FX slots on this mixer track."}
        if show is False:
            return _unsupported(
                "Hiding a mixer FX plugin editor",
                "FL Studio only exposes mixer.focusEditor (focus/show) for mixer effects",
            )
        if not hasattr(mixer, "focusEditor"):
            return _unsupported(
                "Opening a mixer FX plugin editor (mixer.focusEditor)",
                "FL Studio 21+ (API 25+)",
            )
        mixer.focusEditor(idx, slot)
        return {"ok": True, "location": "mixer", "track": idx, "slot": slot}
    if not hasattr(channels, "showEditor"):
        return _unsupported(
            "Showing a channel plugin editor (channels.showEditor)",
            "an FL Studio build exposing channels.showEditor",
        )
    val = -1 if show is None else (1 if show else 0)
    try:
        # showEditor(index, value=-1, useGlobalIndex): value -1 toggles.
        channels.showEditor(idx, val, ug)
    except TypeError:
        relative = _global_to_group_index(idx)
        if relative is None:
            raise ValueError("Open the Channel Rack group containing the target channel, then retry.")
        channels.showEditor(relative, val)
    return {"ok": True, "location": "channel", "index": idx}


def h_plugins_list_mixer_track(p):
    tr = _mixer_track(p["track"])
    out = []
    for s in range(_slot_count(tr)):
        try:
            valid = _plugin_is_valid(tr, s, False)
            out.append({
                "slot": s,
                "valid": valid,
                "name": plugins.getPluginName(tr, s, 0, False) if valid else None,
                "param_count": plugins.getParamCount(tr, s, False) if valid else 0,
            })
        except Exception:
            out.append({"slot": s, "valid": False, "name": None, "param_count": 0})
    return {"slots": out}


# ---- playlist --------------------------------------------------------------

def _pl_info(i):
    # getTrackHeight is NOT in FL's public API; use getattr so a missing
    # attribute doesn't blow up the whole call (the name is evaluated eagerly
    # as an argument, so `_safe(playlist.getTrackHeight, i)` would still raise).
    get_height = getattr(playlist, "getTrackHeight", None)
    return {
        "index": i,
        "name": _safe(playlist.getTrackName, i) or "",
        "color": _int_to_color_hex(_safe(playlist.getTrackColor, i) or 0),
        "is_muted": _safe(playlist.isTrackMuted, i) == 1,
        "is_solo": _safe(playlist.isTrackSolo, i) == 1,
        "height": _safe(get_height, i) if get_height else None,
    }


def h_playlist_count(_):
    return {"count": _playlist_track_count()}


def h_playlist_select_tool(p):
    if not hasattr(playlist, "selectTool"):
        return _unsupported("Playlist tool selection", "FL Studio 2025.2.4 or newer")
    tools = {
        "pencil": ("Pencil", 0), "brush": ("Brush", 1), "delete": ("Del", 2),
        "interpolate": ("IP", 3), "select": ("Sel", 4), "zoom": ("Zoom", 5),
        "slice": ("Cut", 6), "playback": ("Play", 7), "slip": ("Slip", 8),
        "mute": ("Mute", 9), "step": ("Step", 10),
    }
    tool = p["tool"]
    if tool not in tools:
        raise ValueError("Unknown Playlist tool; choose " + ", ".join(tools))
    name, default = tools[tool]
    tool_id = getattr(midi, "EETool_" + name, default)
    playlist.selectTool(tool_id)
    return {"ok": True, "tool": tool, "tool_id": tool_id}


def _playlist_track_count():
    fn = getattr(playlist, "trackCount", None)
    count = _safe(fn) if callable(fn) else None
    if isinstance(count, int) and not isinstance(count, bool) and count > 0:
        return count
    return 0


def _check_playlist_track(value):
    tr = int(value)
    count = _playlist_track_count()
    if count > 0:
        if not 1 <= tr <= count:
            raise ValueError("playlist track %d out of range (1-%d, 1-based)" % (tr, count))
    elif tr < 1:
        raise ValueError("playlist track %d out of range (must be >= 1, 1-based)" % tr)
    return tr


def h_playlist_track_info(p):
    return _pl_info(_check_playlist_track(p["track"]))


def h_playlist_all_tracks(p):
    include_empty = bool(p.get("include_empty", False))
    count = _playlist_track_count()
    out = []
    for i in range(1, count + 1):
        info = _pl_info(i)
        if not include_empty and not info["name"]:
            continue
        out.append(info)
    return {"tracks": out}


def h_playlist_set_track_name(p):
    tr = _check_playlist_track(p["track"]); name = p.get("name", "")
    playlist.setTrackName(tr, name)
    return _pl_info(tr)


def h_playlist_set_track_color(p):
    tr = _check_playlist_track(p["track"])
    playlist.setTrackColor(tr, _color_to_int(p["color"], strict=True))
    return _pl_info(tr)


def h_playlist_mute_track(p):
    tr = _check_playlist_track(p["track"]); muted = p.get("muted")
    # muteTrack(index, value=-1): -1 toggles, 0/1 set explicitly.
    playlist.muteTrack(tr, -1 if muted is None else (1 if muted else 0))
    return _pl_info(tr)


def h_playlist_solo_track(p):
    tr = _check_playlist_track(p["track"]); solo = p.get("solo")
    # soloTrack(index, value=-1, inGroup=False): -1 toggles, 0/1 set explicitly.
    playlist.soloTrack(tr, -1 if solo is None else (1 if solo else 0))
    return _pl_info(tr)


def h_playlist_list_clips(p):
    track = p.get("track")
    clips = []
    # FL API: no direct clip enumeration for playlist exists; best effort via liveRange
    try:
        count = _playlist_track_count()
        for t in (range(1, count + 1) if track is None else [_check_playlist_track(track)]):
            # we cannot enumerate clips on a playlist track via the public Python API
            # so expose the track info only and mark this limitation
            pass
    except Exception:
        pass
    return {"clips": clips, "note": "Playlist clip enumeration is not exposed by the FL Python API. Use resource fl://project for pattern usage."}


def h_playlist_place_pattern(p):
    # There is no direct "place a pattern on a playlist track" API in FL.
    # Workaround: use the channel rack's paint on playlist via keystroke,
    # or expose via launchMapPages — not reliable. We document the limitation.
    return {"ok": False, "error": "playlist.placePattern is not yet supported by FL's Python API; use ui.showWindow('playlist') + manual placement or arrangement jumps."}


def h_playlist_delete_clip(p):
    return {"ok": False, "error": "playlist.deleteClip is not exposed by FL's Python API."}


def h_playlist_refresh(_):
    # FL's public API has no general "repaint the playlist" call (it repaints
    # automatically). refreshLiveClips only touches performance-mode clips.
    if hasattr(playlist, "refreshLiveClips"):
        _safe(playlist.refreshLiveClips, 0)
    return {"ok": True,
            "note": "FL repaints the playlist automatically; no general refresh "
                    "function is exposed by the public Python API."}


MAX_MARKERS = 256


def h_playlist_list_markers(_):
    """Marker names by absolute index. FL exposes names only, not positions; an
    index past the last marker returns an empty name."""
    if not hasattr(arrangement, "getMarkerName"):
        return _unsupported("Marker listing", "arrangement.getMarkerName")
    names = []
    for i in range(MAX_MARKERS):
        try:
            name = arrangement.getMarkerName(i)
        except Exception:
            break
        if not name:
            break
        names.append({"index": i, "name": name})
    return {"ok": True, "markers": names,
            "note": "FL reports marker names only, not their positions; "
                    "arrangement_jump_marker moves the playhead to them."}


def _parse_meter_override(beats_per_bar=None, time_signature=None):
    """Validate optional ``beats_per_bar`` and/or ``time_signature`` overrides.

    Returns ``(quarters_per_bar | None, (num, den) | None)``.
    """
    sig = None
    if time_signature is not None:
        if isinstance(time_signature, str):
            parts = time_signature.strip().split("/")
            if len(parts) != 2:
                raise ValueError("time_signature must look like '7/8' or [num, den]")
            try:
                num, den = int(parts[0].strip()), int(parts[1].strip())
            except ValueError:
                raise ValueError("time_signature numerator and denominator must be integers")
        elif isinstance(time_signature, (list, tuple)) and len(time_signature) == 2:
            raw_n, raw_d = time_signature[0], time_signature[1]
            if (isinstance(raw_n, bool) or isinstance(raw_d, bool)
                    or not isinstance(raw_n, int) or not isinstance(raw_d, int)):
                raise ValueError("time_signature must contain integer [numerator, denominator]")
            num, den = raw_n, raw_d
        elif isinstance(time_signature, dict):
            raw_n, raw_d = time_signature.get("numerator"), time_signature.get("denominator")
            if (isinstance(raw_n, bool) or isinstance(raw_d, bool)
                    or not isinstance(raw_n, int) or not isinstance(raw_d, int)):
                raise ValueError("time_signature dict requires integer 'numerator' and 'denominator'")
            num, den = raw_n, raw_d
        else:
            raise ValueError("time_signature must be 'num/den', [num, den], or {'numerator', 'denominator'}")
        if not (1 <= num <= 32) or den not in (1, 2, 4, 8, 16, 32):
            raise ValueError("time_signature requires numerator 1..32 and denominator in (1, 2, 4, 8, 16, 32)")
        sig = (num, den)

    bpb = None
    if beats_per_bar is not None:
        if (isinstance(beats_per_bar, bool) or not isinstance(beats_per_bar, (int, float))
                or not math.isfinite(float(beats_per_bar)) or not (0.25 <= float(beats_per_bar) <= 32.0)):
            raise ValueError("beats_per_bar must be a finite number between 0.25 and 32")
        bpb = float(beats_per_bar)

    if sig is not None:
        sig_bpb = float(sig[0]) * (4.0 / float(sig[1]))
        if bpb is not None and abs(sig_bpb - bpb) > 1e-6:
            raise ValueError("beats_per_bar (%g) disagrees with time_signature (%d/%d)" % (bpb, sig[0], sig[1]))
        return sig_bpb, sig
    return bpb, None


def _ticks_per_bar(ppq=None, beats_per_bar=None, time_signature=None):
    """Return ``(ticks_per_bar, (num, den) | None)`` for the active project meter.

    Precedence:
    1. Explicit ``time_signature`` / ``beats_per_bar`` override from the caller.
    2. Live ``general.getNumerator()`` / ``general.getDenominator()`` when exposed
       (quarters per bar = ``num * 4 / den``: 3/4 -> 3, 6/8 -> 3, 7/8 -> 3.5).
    3. ``general.getRecPPB()`` fallback on FL builds without numerator/denominator
       getters. Note: ``getRecPPB`` reports FL's pulses per bar (or 0 when unavailable);
       older FL builds that lack time-signature getters may only reflect quarter-note bar
       divisions, in which case callers should pass ``beats_per_bar`` or ``time_signature``.
    4. Final fallback to 4/4 (``ppq * 4``).
    """
    override_bpb, override_sig = _parse_meter_override(
        beats_per_bar=beats_per_bar,
        time_signature=time_signature,
    )
    if ppq is None:
        ppq = _safe(general.getRecPPQ) or 0
    if override_bpb is not None:
        return float(ppq) * override_bpb, override_sig
    num = _safe(general.getNumerator) if hasattr(general, "getNumerator") else None
    den = _safe(general.getDenominator) if hasattr(general, "getDenominator") else None
    if (not isinstance(num, bool) and not isinstance(den, bool)
            and isinstance(num, (int, float)) and isinstance(den, (int, float))
            and num > 0 and den > 0):
        quarters_per_bar = float(num) * (4.0 / float(den))
        return float(ppq) * quarters_per_bar, (int(num), int(den))
    ppb = _safe(general.getRecPPB) if hasattr(general, "getRecPPB") else None
    if not isinstance(ppb, bool) and isinstance(ppb, (int, float)) and ppb > 0:
        return float(ppb), None
    return float(ppq) * 4.0, (4, 4)


def h_playlist_add_marker(p):
    """Add an auto-time marker at ``position_bars`` using the active project time signature.

    Accepts optional ``beats_per_bar`` (quarter-note beats per bar, 0.25..32) and/or
    ``time_signature`` (``"7/8"``, ``[7, 8]``, or ``{"numerator": 7, "denominator": 8}``)
    to override FL's live meter detection when ``getNumerator``/``getDenominator`` are absent.
    """
    pos_bars_raw = p.get("position_bars", 0)
    if isinstance(pos_bars_raw, bool) or not isinstance(pos_bars_raw, (int, float)):
        raise ValueError("position_bars must be a finite number >= 0")
    pos_bars = float(pos_bars_raw)
    if not math.isfinite(pos_bars) or pos_bars < 0:
        raise ValueError("position_bars must be a finite number >= 0")
    override_bpb, override_sig = _parse_meter_override(
        beats_per_bar=p.get("beats_per_bar"),
        time_signature=p.get("time_signature"),
    )
    name = p.get("name", "")
    try:
        ppq = general.getRecPPQ()
        if override_bpb is not None:
            ticks_per_bar, time_sig = float(ppq) * override_bpb, override_sig
        else:
            ticks_per_bar, time_sig = _ticks_per_bar(ppq)
        ticks = int(round(pos_bars * ticks_per_bar))
        if hasattr(arrangement, "addAutoTimeMarker"):
            arrangement.addAutoTimeMarker(ticks, name)
            out = {
                "ok": True,
                "position_bars": pos_bars,
                "position_ticks": ticks,
                "ticks_per_bar": ticks_per_bar,
                "name": name,
            }
            if time_sig is not None:
                out["time_signature"] = "%d/%d" % time_sig
            return out
    except Exception as e:
        return {"ok": False, "error": str(e)}
    return {"ok": False, "error": "arrangement.addAutoTimeMarker not available"}


def h_playlist_delete_marker(p):
    return {"ok": False, "error": "arrangement.* does not expose deleteMarker."}


# ---- arrangement -----------------------------------------------------------

def h_arr_current(_):
    """FL's public API doesn't enumerate arrangements; return what we can."""
    return {"index": 0, "name": "current",
            "note": "FL's Python API doesn't expose arrangement switching."}


def h_arr_list(_):
    return {"arrangements": [{"index": 0, "name": "current"}],
            "note": "FL's Python API doesn't expose arrangement enumeration."}


def h_arr_select(p):
    return {"ok": False, "error": "arrangement switching is not exposed by FL's Python API."}


def h_arr_selection_status(_):
    start, end = arrangement.selectionStart(), arrangement.selectionEnd()
    active = (bool(arrangement.selectionIsActive()) if hasattr(arrangement, "selectionIsActive")
              else end > start >= 0)
    ticks_per_bar, time_sig = _ticks_per_bar()
    out = {
        "active": active,
        "start_tick": start,
        "end_tick": end,
        "ticks_per_bar": int(round(ticks_per_bar)),
        "can_set": hasattr(arrangement, "selectionSet") and hasattr(arrangement, "selectionClear"),
    }
    if time_sig is not None:
        out["time_signature"] = "%d/%d" % time_sig
    return out


def h_arr_set_selection(p):
    if not hasattr(arrangement, "selectionSet"):
        return _unsupported("Playlist selection", "arrangement.selectionSet")
    if "start_tick" in p and "end_tick" in p:
        start, end = int(p["start_tick"]), int(p["end_tick"])
    else:
        ticks, _sig = _ticks_per_bar(
            beats_per_bar=p.get("beats_per_bar"),
            time_signature=p.get("time_signature"),
        )
        start = round((float(p["start_bar"]) - 1) * ticks)
        end = round((float(p["end_bar"]) - 1) * ticks)
    if start < 0 or end <= start:
        raise ValueError("Selection needs 1 <= start_bar < end_bar")
    arrangement.selectionSet(start, end, False, True, False)
    return h_arr_selection_status({})


def h_arr_clear_selection(_):
    if not hasattr(arrangement, "selectionClear"):
        return _unsupported("Clear playlist selection", "arrangement.selectionClear")
    arrangement.selectionClear()
    return h_arr_selection_status({})


def h_arr_jump_marker(p):
    direction = int(p.get("direction", 1))
    if hasattr(arrangement, "jumpToMarker"):
        arrangement.jumpToMarker(direction, False)
        return {"direction": direction}
    return {"ok": False, "error": "arrangement.jumpToMarker not available"}


def h_arr_play_time(_):
    try:
        return {
            "position_ticks": transport.getSongPos(2),
            "position_bars": transport.getSongPos(3),
            "position_seconds": transport.getSongPos(1),
        }
    except Exception:
        return {}


# ---- automation -------------------------------------------------------------
#
# Automation is recorded live: arm + play the transport, then write parameter
# values at the right musical times so FL captures an automation clip. The naive
# approach (time.sleep between points) would block FL inside
# OnIdle and FREEZE the whole UI for the duration. Instead we schedule each
# point as an absolute monotonic deadline and apply it from a callback without
# sleeping — FL stays fully responsive while the clip records.

def _seconds_per_bar():
    bpm = mixer.getCurrentTempo() / 1000.0
    return (60.0 / max(1e-6, bpm)) * _beats_per_bar()


def _rec_tempo(bpm):
    general.processRECEvent(
        midi.REC_Tempo,
        int(round(bpm * 1000)),
        midi.REC_Control | midi.REC_UpdateControl,
    )


# Arming Record makes FL ask "What would you like to record?" in a modal
# "Recording" dialog, unless the user ticked "Don't show this in the future".
# While it is open every edit raises "Operation unsafe at current time", and
# transport.start() closes it and cancels the arm. Starting in the same callback
# that armed Record cancels the arm too. Verified on FL 26.1.7. So the recording
# arms in one tick, waits for the prompt to be answered (the MCP server answers it
# on Windows), starts playback in a later tick, and times points from there.
RECORD_PROMPT_CAPTION = "Recording"
_RECORD_PROMPT_CAPTIONS = frozenset({
    "recording",
    "aufnahme",
    "enregistrement",
    "grabación",
    "grabacion",
    "registrazione",
    "gravação",
    "gravacao",
    "录制",
    "錄製",
    "録音",
    "녹음",
    "запись",
})
AUTO_START_TIMEOUT = 20.0   # seconds to wait for the prompt and for playback to start
AUTO_ARM_SETTLE = 0.3       # seconds between arming and starting (the prompt appears late)
AUTO_LATE_LIMIT = 2.0       # seconds an "unsafe" point is retried past its time


def _set_auto_state(state):
    global _auto_state, _auto_since, _last_heartbeat
    _auto_state = state
    _auto_since = time.monotonic()
    if state is None:
        _last_heartbeat = float("-inf")   # report "done" in this tick's heartbeat


def _record_prompt_open():
    caption = _safe(ui.getFocusedFormCaption) if hasattr(ui, "getFocusedFormCaption") else None
    if isinstance(caption, str) and caption.strip().casefold() in _RECORD_PROMPT_CAPTIONS:
        return True
    # Localized FL Studio builds show a modal dialog with a translated title and
    # focused form ID -1 while Record is armed; detect it even for unseen locales.
    form_id = _safe(ui.getFocusedFormID) if hasattr(ui, "getFocusedFormID") else None
    is_rec = _safe(transport.isRecording) if hasattr(transport, "isRecording") else None
    if form_id == -1 and is_rec == 1:
        return True
    return False


def _abort_automation(reason):
    _log("automation aborted: %s" % reason)
    del _auto_jobs[:]
    _set_auto_state("finish")


def _enqueue_automation(points, apply_value, value_key="value", label=""):
    """Schedule `points` ([{time_bars, <value_key>}]) for callback processing.
    `apply_value(float)` writes one value. Returns immediately."""
    if not points:
        return {"ok": False, "error": "no points"}
    try:
        spb = _seconds_per_bar()
        sched = []
        for pt in points:
            t_bars = float(pt.get("time_bars", 0.0))
            val = float(pt[value_key])
            if not math.isfinite(t_bars) or not math.isfinite(val):
                return {"ok": False, "error": "automation points must have finite time_bars and %s" % value_key}
            sched.append((max(0.0, t_bars) * spb, val))
        sched.sort(key=lambda x: x[0])
        job = {"sched": sched, "idx": 0, "apply": apply_value, "label": label, "t0": None}

        if _auto_state in (None, "finish"):
            _song_transport()
            if transport.isRecording() == 0:
                transport.record()   # arm; FL may now show its "Recording" prompt
            _set_auto_state("arm")
        elif _auto_state == "roll":
            job["t0"] = time.monotonic()
        _auto_jobs.append(job)
        total_bars = max((float(pt.get("time_bars", 0.0)) for pt in points), default=0.0)
        return {
            "ok": True,
            "scheduled": len(sched),
            "label": label,
            "approx_duration_sec": round(total_bars * spb, 2),
            "start_timeout_sec": AUTO_START_TIMEOUT,
            "mode": "async",
            "note": "Recording live without blocking FL's UI; playback starts once "
                    "Record is armed and the clip finishes after the last point. "
                    "FL records what its recording filter allows (right-click "
                    "Record): 'Automation' must be on, and with 'Audio into Edison' "
                    "on FL also opens Edison and records audio.",
        }
    except Exception as e:
        return {"ok": False, "error": "%s: %s" % (type(e).__name__, e)}


def _apply_due_points(now):
    for job in _auto_jobs:
        sched = job["sched"]
        while job["idx"] < len(sched) and job["t0"] + sched[job["idx"]][0] <= now:
            try:
                job["apply"](sched[job["idx"]][1])
            except Exception as e:
                late = now - (job["t0"] + sched[job["idx"]][0])
                if "unsafe" in str(e).lower() and late < AUTO_LATE_LIMIT:
                    break   # FL is busy (dialog, plugin loading); retry next tick
                _log("automation apply (%s) failed: %s" % (job.get("label"), e))
            job["idx"] += 1
    _auto_jobs[:] = [j for j in _auto_jobs if j["idx"] < len(j["sched"])]


def _process_automation():
    """Advance the live automation recording. Runs on every bridge tick, never sleeps.

    States: "arm" (Record was armed during this tick), "start" (waiting for the
    record prompt to be answered), "starting" (playback requested), "roll"
    (applying points), "finish" (stopping playback and disarming Record)."""
    if _auto_state is None:
        return
    now = time.monotonic()
    waited = now - _auto_since
    try:
        if _auto_state == "arm":
            _set_auto_state("start")
        elif _auto_state == "start":
            if _record_prompt_open():
                if waited > AUTO_START_TIMEOUT:
                    _abort_automation("FL's 'What would you like to record?' prompt "
                                      "was not answered")
            elif waited < AUTO_ARM_SETTLE:
                pass    # give the prompt time to appear before touching the transport
            elif transport.isRecording() == 0:
                _abort_automation("Record is not armed (the record prompt was closed?)")
            else:
                _song_transport()
                if transport.isPlaying() == 0:
                    transport.start()   # toggles play/pause, so only once
                _set_auto_state("starting")
        elif _auto_state == "starting":
            if transport.isPlaying() == 1:
                for job in _auto_jobs:
                    job["t0"] = now
                _set_auto_state("roll")
            elif waited > AUTO_START_TIMEOUT:
                _abort_automation("playback did not start")
        if _auto_state == "roll":
            _apply_due_points(now)
            if not _auto_jobs:
                _set_auto_state("finish")
        if _auto_state == "finish":
            _song_transport()
            if transport.isPlaying() == 1:
                transport.stop()
            if transport.isRecording() == 1:
                transport.record()  # disarm; never toggles Record on
            _set_auto_state(None)
    except Exception as e:
        # Usually "Operation unsafe" while FL is busy: retry on the next tick.
        if waited > AUTO_START_TIMEOUT:
            _log("automation gave up in state %s: %s" % (_auto_state, e))
            del _auto_jobs[:]
            _set_auto_state(None)


def _check_automation_channel(ch):
    count = channels.channelCount(True)
    if not 0 <= ch < count:
        return {
            "ok": False,
            "error": (
                "channel index %d out of range (0-%d)" % (ch, count - 1)
                if count > 0
                else "channel index %d out of range (no channels)" % ch
            ),
            "hint": "Use channel_all to list valid 0-based global channel indices.",
        }
    return None


def h_automation_record_tempo(p):
    return _enqueue_automation(p.get("points", []), _rec_tempo,
                               value_key="bpm", label="tempo")


def h_automation_record_channel_volume(p):
    ch = int(p["channel"])
    err = _check_automation_channel(ch)
    if err:
        return err
    return _enqueue_automation(
        p.get("points", []),
        lambda v: channels.setChannelVolume(ch, v, 0, True),
        label="channel_volume")


def h_automation_record_channel_pan(p):
    ch = int(p["channel"])
    err = _check_automation_channel(ch)
    if err:
        return err
    return _enqueue_automation(
        p.get("points", []),
        lambda v: channels.setChannelPan(ch, v, 0, True),
        label="channel_pan")


def h_automation_record_mixer_volume(p):
    tr = _mixer_track(p["track"])
    return _enqueue_automation(
        p.get("points", []),
        lambda v: mixer.setTrackVolume(tr, v),
        label="mixer_volume")


def h_automation_record_plugin_param(p):
    loc = p.get("location", "channel")
    if loc == "channel":
        err = _check_automation_channel(int(p["channel"]))
        if err:
            return err
    target, error = _plugin_target({**p, "index": p["channel"]})
    if error:
        return error
    idx, slot, ug = target
    param = int(p["param"])
    if param < 0:
        return {"ok": False, "error": "param index %d must be >= 0" % param,
                "hint": "Use plugin_params or plugin_find_param to resolve valid parameter indices."}
    param_count = _safe(plugins.getParamCount, idx, slot, ug) if hasattr(plugins, "getParamCount") else None
    if isinstance(param_count, int) and not isinstance(param_count, bool) and param_count > 0 and param >= param_count:
        return {"ok": False, "error": "param index %d out of range (0-%d)" % (param, param_count - 1),
                "hint": "Use plugin_params or plugin_find_param to resolve valid parameter indices."}
    return _enqueue_automation(
        p.get("points", []),
        lambda v: plugins.setParamValue(v, param, idx, slot, 0, ug),
        label="plugin_param")


# ---- project ---------------------------------------------------------------

def h_project_metadata(_):
    changed = _safe(general.getChangedFlag) if hasattr(general, "getChangedFlag") else None
    ppq = _safe(general.getRecPPQ)
    ppb = _safe(general.getRecPPB) if hasattr(general, "getRecPPB") else None
    bars_mode = getattr(midi, "SONGLENGTH_BARS", 3)
    ticks_mode = getattr(midi, "SONGLENGTH_ABSTICKS", 2)
    song_pos_bars = _safe(transport.getSongPos, bars_mode) if hasattr(transport, "getSongPos") else None
    if song_pos_bars is None and hasattr(transport, "getSongPos"):
        ticks = _safe(transport.getSongPos, ticks_mode)
        if (isinstance(ticks, (int, float)) and not isinstance(ticks, bool)
                and isinstance(ppq, (int, float)) and not isinstance(ppq, bool) and ppq > 0):
            beats = _beats_per_bar()
            song_pos_bars = round(1.0 + float(ticks) / float(ppq * beats), 3) if beats > 0 else None
    if (isinstance(song_pos_bars, bool)
            or not isinstance(song_pos_bars, (int, float))
            or not math.isfinite(float(song_pos_bars))):
        song_pos_bars = None
    raw_hint = _safe(transport.getSongPosHint) if hasattr(transport, "getSongPosHint") else None
    time_str = str(raw_hint) if raw_hint is not None else None
    left_mode = getattr(midi, "PEAK_L", 0)
    right_mode = getattr(midi, "PEAK_R", 1)
    raw_pl = _safe(mixer.getTrackPeaks, 0, left_mode) if hasattr(mixer, "getTrackPeaks") else None
    raw_pr = _safe(mixer.getTrackPeaks, 0, right_mode) if hasattr(mixer, "getTrackPeaks") else None
    peak_l = (float(raw_pl)
              if isinstance(raw_pl, (int, float)) and not isinstance(raw_pl, bool) and math.isfinite(float(raw_pl))
              else None)
    peak_r = (float(raw_pr)
              if isinstance(raw_pr, (int, float)) and not isinstance(raw_pr, bool) and math.isfinite(float(raw_pr))
              else None)
    is_playing = bool(_safe(transport.isPlaying)) if hasattr(transport, "isPlaying") else False
    is_recording = bool(_safe(transport.isRecording)) if hasattr(transport, "isRecording") else False
    return {
        "version": _safe(general.getVersion),
        "tempo": mixer.getCurrentTempo() / 1000.0,
        "ppq": ppq,
        "ppb": ppb,
        "channel_count": channels.channelCount(True),
        "mixer_tracks": _mixer_track_count(),
        "pattern_count": patterns.patternCount(),
        "selected_pattern": patterns.patternNumber(),
        "selected_channel": channels.selectedChannel(canBeNone=True, indexGlobal=True),
        "is_playing": is_playing,
        "is_recording": is_recording,
        "song_pos_bars": song_pos_bars,
        "bar": song_pos_bars,
        "time_str": time_str,
        "peak_l": peak_l,
        "peak_r": peak_r,
        "loop_mode": "song" if transport.getLoopMode() == 1 else "pattern",
        "metronome": _safe(general.getUseMetronome) if hasattr(general, "getUseMetronome") else None,
        "has_unsaved_changes": None if changed is None else bool(changed),
        **{key: _safe(getattr(general, fn)) for key, fn in (
            ("title", "getProjectTitle"), ("author", "getProjectAuthor"), ("genre", "getProjectGenre"))
           if hasattr(general, fn)},
    }


def h_project_snapshot(_):
    summary = h_mixer_snapshot({})
    fed = {c["fx_track"] for c in summary["channels"]}
    buses = {dst for t in summary["tracks"] for dst in (t["sends"] or []) if dst}
    tracks = []
    for track in summary["tracks"]:
        index = track["index"]
        if (index == 0 or index in fed or index in buses or track["slots"] or track["peak"]
                or track["is_solo"] or track["is_muted"] or track["is_armed"]
                or track["name"] not in ("", "Insert %d" % index)
                or track["sends"] not in (None, [0]) or track["pan"] or track["stereo_separation"]
                or abs(track["volume"] - 0.8) > 0.001):
            if track["volume_db"] is not None and not math.isfinite(track["volume_db"]):
                track["volume_db"] = None
            tracks.append(track)
    return {"metadata": h_project_metadata({}), "transport": h_transport_status({}),
            "patterns": h_patterns_list({})["patterns"], "channels": summary["channels"],
            "mixer_tracks": tracks}


def h_project_new(p):
    return {"ok": False, "error": "project.new requires UI interaction (File > New); not exposed by the Python API."}


def h_project_open(p):
    return {"ok": False, "error": "opening files requires UI interaction; not supported via API."}


def h_project_save(_):
    fpt = _fpt("FPT_Save")
    if fpt is None:
        return {"ok": False, "error": "midi.FPT_Save not available — user must press Ctrl+S."}
    transport.globalTransport(fpt, 1)
    return {"ok": True}


def h_project_save_as(p):
    fpt = _fpt("FPT_SaveNew")
    if fpt is None:
        return {"ok": False, "error": "midi.FPT_SaveNew not available."}
    transport.globalTransport(fpt, 1)
    return {"ok": True, "note": "FL will prompt for a filename"}


def h_project_load_status(_):
    """Whether FL is still loading, what tells a finished load, and the last OnProjectLoad.

    Runs while FL loads (_SAFE_WHILE_BUSY), so it must not read a channel or a plugin."""
    changed_info = _safe(h_project_changed_flag, {})
    undo_count = _safe(general.getUndoHistoryCount) if hasattr(general, "getUndoHistoryCount") else None
    undo_pos = _safe(general.getUndoHistoryPos) if hasattr(general, "getUndoHistoryPos") else None
    undo_last = _safe(general.getUndoHistoryLast) if hasattr(general, "getUndoHistoryLast") else None
    channel_count = _safe(channels.channelCount, True) if hasattr(channels, "channelCount") else None
    return {
        "ok": True,
        "last_project_load": _LAST_PROJECT_LOAD,
        "busy": _fl_is_busy(),
        "changed": changed_info.get("changed") if isinstance(changed_info, dict) else None,
        "undo": [undo_count, undo_pos, undo_last],
        "channel_count": channel_count,
    }


def h_project_changed_flag(_):
    """general.getChangedFlag(): 0 = saved, 1 = changed, 2 = changed but auto-saved."""
    if not hasattr(general, "getChangedFlag"):
        return _unsupported("The project changed flag (general.getChangedFlag)", "FL Studio with API version 1+")
    flag = general.getChangedFlag()
    try:
        flag = int(flag)
    except (TypeError, ValueError):
        flag = 1 if flag else 0
    return {"ok": True, "changed": bool(flag), "flag": flag}


def _step_undo_history(step):
    # A focused plugin with its own undo (Sytrus) takes the command instead of FL.
    refocused = _unfocus_plugin()
    # FL steps after this callback, so the server compares the history with this one.
    before = h_project_undo_history({})
    step()
    return _with_refocus({"ok": True, "history_before": before}, refocused)


def h_project_undo(_):
    return _step_undo_history(general.undoUp)


def h_project_redo(_):
    return _step_undo_history(general.undoDown)


def h_project_undo_history(_):
    """FL's API exposes count + current position + a hint for the topmost entry,
    but NOT per-index names. Return what we can."""
    try:
        count = general.getUndoHistoryCount()
        pos = general.getUndoHistoryPos() if hasattr(general, "getUndoHistoryPos") else None
        last = general.getUndoHistoryLast() if hasattr(general, "getUndoHistoryLast") else None
        hint = general.getUndoLevelHint() if hasattr(general, "getUndoLevelHint") else None
        return {"count": count, "position": pos, "last": last, "hint": hint}
    except Exception as e:
        return {"count": 0, "error": str(e)}


def h_project_save_undo(p):
    general.saveUndo(p.get("name", "fLMCP edit"), int(p.get("flags", 0)))
    return {"ok": True}


def h_project_render(p):
    return {"ok": False, "error": "Rendering requires FL's render dialog; call ui.showWindow('playlist') then user triggers Ctrl+R."}


def h_project_version(_):
    """Return FL Studio's version string (ui.getVersion) alongside integer api_version."""
    api_ver = _safe(general.getVersion) if hasattr(general, "getVersion") else None
    if isinstance(api_ver, bool) or not isinstance(api_ver, int):
        api_ver = None
    fl_ver = _safe(ui.getVersion) if hasattr(ui, "getVersion") else None
    if isinstance(fl_ver, str) and fl_ver.strip():
        fl_version = fl_ver.strip()
    elif isinstance(fl_ver, int) and not isinstance(fl_ver, bool) and fl_ver > 0:
        fl_version = str(fl_ver)
    else:
        fl_version = "unknown"
    out = {
        "fl_version": fl_version,
        "version": fl_version,
        "api_version": api_ver,
    }
    if api_ver is not None:
        out["version_int"] = api_ver
    return out


# ---- ui --------------------------------------------------------------------

# FL exposes widPluginEffect / widPluginGenerator (there is no single
# `widPlugin`). "plugin" defaults to the generator (instrument) editor, which is
# the usual intent for a channel plugin; the two specific names are also exposed.
_WIN_IDS = {
    "mixer": getattr(midi, "widMixer", 0),
    "channel_rack": getattr(midi, "widChannelRack", 1),
    "playlist": getattr(midi, "widPlaylist", 2),
    "piano_roll": getattr(midi, "widPianoRoll", 3),
    "browser": getattr(midi, "widBrowser", 4),
    "plugin": getattr(midi, "widPluginGenerator", 7),
    "plugin_generator": getattr(midi, "widPluginGenerator", 7),
    "plugin_effect": getattr(midi, "widPluginEffect", 6),
}


def h_ui_focused(_):
    # ui.getFocused(widget) returns whether THAT widget is focused, so scan the
    # known windows to find which one currently has focus.
    focused_name = None
    focused_id = None
    for name, wid in _WIN_IDS.items():
        try:
            if ui.getFocused(wid) == 1:
                focused_name = name
                focused_id = wid
                break
        except Exception:
            pass
    return {
        "focused_window": focused_name,
        "window_id": focused_id,
        "focused_form_id": _safe(ui.getFocusedFormID) if hasattr(ui, "getFocusedFormID") else None,
        "focused_form_caption": (_safe(ui.getFocusedFormCaption)
                                 if hasattr(ui, "getFocusedFormCaption") else None),
        "in_popup_menu": bool(_safe(ui.isInPopupMenu) == 1) if hasattr(ui, "isInPopupMenu") else False,
    }


def h_ui_show_window(p):
    wid = _WIN_IDS.get(p.get("name", "channel_rack"), 1)
    ui.showWindow(wid)
    if p.get("focus", True):
        try:
            ui.setFocused(wid)
        except Exception:
            pass
    return {"shown": p.get("name")}


def h_ui_hide_window(p):
    wid = _WIN_IDS.get(p.get("name", "channel_rack"), 1)
    try:
        ui.hideWindow(wid)
    except Exception:
        pass
    return {"hidden": p.get("name")}


def h_ui_hint(p):
    ui.setHintMsg(p.get("message", ""))
    return {"ok": True}


def h_ui_show_picker(p):
    """ui.showPicker(mode, category) exists from FL 2026 (26.1): 0 = plugins, 1 = project."""
    if not hasattr(ui, "showPicker"):
        return _unsupported("The picker panel", "FL Studio 2026 (26.1+)")
    modes = {"plugin": 0, "plugins": 0, "project": 1}
    mode = modes.get(str(p.get("mode", "plugin")).lower())
    if mode is None:
        raise ValueError("mode must be 'plugin' or 'project'")
    ui.showPicker(mode, int(p.get("category", -1)))
    return {"ok": True, "shown": "plugin" if mode == 0 else "project"}


def _browser_focus():
    out = {}
    for key, fn in (("caption", "getFocusedNodeCaption"), ("file_type", "getFocusedNodeFileType")):
        getter = getattr(ui, fn, None)
        out[key] = _safe(getter) if getter is not None else None
    return out


def _int_param(p, key, default=None):
    value = p.get(key, default)
    if value is None:
        return None
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value != int(value)):
        raise ValueError("%s must be an integer" % key)
    return int(value)


def h_ui_browser_navigate(p):
    """Move the browser selection. direction > 0 = next, < 0 = previous (FL's 0),
    0 = stay; shift expands folders. `tab` < 0 / > 0 switches one browser tab left /
    right (ui.navigateBrowserTabs takes FPT_Left / FPT_Right, not a signed step)."""
    direction = _int_param(p, "direction", 0)
    tab = _int_param(p, "tab")
    shift = bool(p.get("shift", False))
    needed = ["getFocusedNodeCaption"]
    if direction:
        needed.append("navigateBrowser")
    if tab:
        needed.append("navigateBrowserTabs")
    missing = [name for name in needed if not hasattr(ui, name)]
    if missing:
        return _unsupported("Browser navigation (ui.%s)" % ", ui.".join(missing), "FL Studio 20.7+ (API 20+)")
    out = {"ok": True}
    if tab:
        out["tab"] = ui.navigateBrowserTabs(_fpt("FPT_Left", 42) if tab < 0 else _fpt("FPT_Right", 43))
    if direction:
        # FL reads 0 as "previous" and > 0 as "next".
        out["item"] = ui.navigateBrowser(1 if direction > 0 else 0, shift)
    out["direction"] = direction
    out["shift"] = shift
    out.update(_browser_focus())
    return out


_BROWSER_SELECT = {
    "select": "selectBrowserMenuItem",
    "preview": "previewBrowserMenuItem",
    "toggle": "toggleBrowserNode",
}


def h_ui_browser_select(p):
    """Use preview for samples and toggle for folders. The default select calls
    ui.selectBrowserMenuItem, which may open the File menu on some FL builds.
    """
    action = str(p.get("action", "select")).strip().lower()
    fn_name = _BROWSER_SELECT.get(action)
    if fn_name is None:
        raise ValueError("action must be one of: %s" % ", ".join(sorted(_BROWSER_SELECT)))
    fn = getattr(ui, fn_name, None)
    if fn is None:
        return _unsupported("Browser %s (ui.%s)" % (action, fn_name), "FL Studio 20.7+ (API 20+)")
    fn()
    out = {"ok": True, "action": action}
    out.update(_browser_focus())
    return out


# Settable snap modes, in FL's order: (name, midi constant, value in FL 2026's midi.py).
_SNAP_MODES = (
    ("line", "Snap_Line", 0),
    ("cell", "Snap_Cell", 1),
    ("none", "Snap_None", 3),
    ("sixth_step", "Snap_SixthStep", 4),
    ("fourth_step", "Snap_FourthStep", 5),
    ("third_step", "Snap_ThirdStep", 6),
    ("half_step", "Snap_HalfStep", 7),
    ("step", "Snap_Step", 8),
    ("sixth_beat", "Snap_SixthBeat", 9),
    ("fourth_beat", "Snap_FourthBeat", 10),
    ("third_beat", "Snap_ThirdBeat", 11),
    ("half_beat", "Snap_HalfBeat", 12),
    ("beat", "Snap_Beat", 13),
    ("bar", "Snap_Bar", 14),
    ("events", "Snap_Events", 16),
    ("markers", "Snap_Markers", 17),
)


def _snap_codes():
    """[(name, code)] in FL's order, read from midi.py where it defines them."""
    return [(name, getattr(midi, const, default)) for name, const, default in _SNAP_MODES]


def _snap_name(code):
    for name, value in _snap_codes():
        if value == code:
            return name
    return None


def _snap_mode_param(p):
    """The requested snap code (a midi.Snap_* value or a name like 'half_beat'), or None."""
    value = p.get("mode")
    if isinstance(value, str):
        text = value.strip()
        if text.lstrip("-").isdigit():
            value = int(text)
        else:
            key = "".join(ch for ch in text.lower() if ch.isalnum())
            for name, code in _snap_codes():
                if key in (name.replace("_", ""), "snap" + name.replace("_", "")):
                    return code
            raise ValueError("Unknown snap mode %r; use one of: %s"
                             % (text, ", ".join(name for name, _ in _snap_codes())))
    mode = _int_param({"mode": value}, "mode")
    if mode is None:
        return None
    if mode not in [code for _, code in _snap_codes()]:
        raise ValueError("mode %d is not a settable midi.Snap_* value; valid: %s"
                         % (mode, ", ".join("%d=%s" % (code, name) for name, code in _snap_codes())))
    return mode


def h_ui_snap_mode(p):
    """Read the global snap mode, and set it when `mode` (a midi.Snap_* value or name) is given."""
    if not hasattr(ui, "getSnapMode"):
        return _unsupported("Snap mode (ui.getSnapMode)", "FL Studio 20.7+")
    previous = _safe(ui.getSnapMode)
    mode = _snap_mode_param(p)
    if mode is None:
        return {"ok": True, "mode": previous, "name": _snap_name(previous)}
    if hasattr(ui, "setSnapMode"):
        ui.setSnapMode(mode)
        how = "absolute"
    elif hasattr(ui, "snapMode") and _snap_name(previous) is not None:
        # Relative shift through FL's list, which skips the unused codes (2, 15).
        order = [code for _, code in _snap_codes()]
        ui.snapMode(order.index(mode) - order.index(previous))
        how = "relative"
    else:
        return _unsupported("Setting the snap mode (ui.setSnapMode)", "FL Studio 20.7+")
    # Report the requested mode: readbacks can lag until this callback returns.
    return {"ok": True, "mode": mode, "name": _snap_name(mode), "previous": previous, "method": how}


def _show_piano_roll(ch):
    """Open the piano roll of global channel `ch`, also when it already shows another channel.

    Selecting a channel doesn't move an open piano roll (FL 26.2.3), and a script would then
    edit the notes of the channel it still shows. The event editor call names the channel, but
    it closes the window when that channel is already shown, so the window is closed first.
    Closing it can focus a plugin window, which selects that plugin's channel: selecting alone
    isn't enough either.
    """
    ui.hideWindow(_WIN_IDS["piano_roll"])
    channels.selectOneChannel(ch, True)
    ui.openEventEditor(channels.getRecEventId(ch, True) + midi.REC_Chan_PianoRoll, midi.EE_PR)
    ui.showWindow(_WIN_IDS["piano_roll"])
    try:
        ui.setFocused(_WIN_IDS["piano_roll"])
    except Exception:
        pass


def h_ui_open_piano_roll(p):
    ch = (channels.selectedChannel(canBeNone=True, indexGlobal=True)
          if p.get("channel") is None else int(p["channel"]))
    if ch is None or not 0 <= ch < channels.channelCount(True):
        raise ValueError("Select a valid global channel before opening its piano roll")
    if p.get("pattern") is not None:
        patterns.jumpToPattern(_check_pattern_index(int(p["pattern"])))
    _show_piano_roll(ch)
    return {"ok": True, "channel": ch}


def h_ui_selected_channel(_):
    idx = channels.selectedChannel(canBeNone=True, indexGlobal=True)
    if idx is None or idx < 0:
        return {"channel": None}
    return {"channel": _ch_info(idx)}


def h_ui_scroll_to_channel(p):
    # Best effort — there's no direct 'scrollTo' API for channel rack.
    channels.selectOneChannel(int(p["channel"]), True)
    return {"ok": True}


# ---- piano roll (staging only — real edit happens in pyscript via keystroke) ----

def _stage_piano_roll_request(request):
    try:
        with open(PR_REQUEST, "r", encoding="utf-8") as request_file:
            existing = json.load(request_file)
    except Exception:
        existing = []
    if not isinstance(existing, list):
        existing = []
    existing.append(request)
    _write_json(PR_REQUEST, existing)


def _prepare_piano_roll(channel, pattern):
    """Make sure the right channel's piano roll is open before keystroke is sent."""
    if pattern is not None:
        patterns.jumpToPattern(int(pattern))
    _show_piano_roll(int(channel))


def _read_piano_roll_state():
    try:
        with open(PR_STATE, "r", encoding="utf-8") as state_file:
            return json.load(state_file)
    except Exception:
        return None


def h_pianoroll_add_notes(p):
    _prepare_piano_roll(p["channel"], p.get("pattern"))
    if p.get("clear_first"):
        _stage_piano_roll_request({"action": "clear"})
    _stage_piano_roll_request({"action": "add_notes", "notes": p.get("notes", [])})
    return {"staged": True, "needs_keystroke": True, "request_file": str(PR_REQUEST)}


def h_pianoroll_add_chord(p):
    _prepare_piano_roll(p["channel"], p.get("pattern"))
    bpb = _beats_per_bar()
    _stage_piano_roll_request({
        "action": "add_chord",
        "time": float(p.get("time_bars", 0.0)) * bpb,
        "duration": float(p.get("duration_bars", 1.0)) * bpb,
        "notes": [{"midi": n, "velocity": float(p.get("velocity", 0.8))} for n in p["midi_notes"]],
    })
    return {"staged": True, "needs_keystroke": True, "request_file": str(PR_REQUEST)}


def h_pianoroll_add_arpeggio(p):
    """Expand arpeggio to linear notes before staging."""
    notes_midi = list(p["midi_notes"])
    direction = p.get("direction", "up")
    if direction == "down":
        notes_midi.reverse()
    elif direction == "updown":
        notes_midi = notes_midi + notes_midi[-2:0:-1]
    elif direction == "random":
        import random
        random.shuffle(notes_midi)

    step_bars = float(p.get("step_bars", 0.25))
    dur_bars = float(p.get("note_duration_bars", 0.25))
    start_bars = float(p.get("time_bars", 0.0))
    repeats = int(p.get("repeats", 1))
    bpb = _beats_per_bar()

    total_notes = len(notes_midi) * repeats
    out = []
    for i in range(total_notes):
        out.append({
            "midi": notes_midi[i % len(notes_midi)],
            "time": (start_bars + i * step_bars) * bpb,  # quarter-notes for pyscript
            "duration": dur_bars * bpb,
            "velocity": float(p.get("velocity", 0.8)),
        })
    _prepare_piano_roll(p["channel"], p.get("pattern"))
    _stage_piano_roll_request({"action": "add_notes", "notes": out})
    return {"staged": True, "needs_keystroke": True, "notes": len(out)}


def h_pianoroll_delete_notes(p):
    _prepare_piano_roll(p["channel"], p.get("pattern"))
    bpb = _beats_per_bar()
    # pyscript expects time in quarter notes
    norm = [{"midi": n["midi"], "time": float(n["time_bars"]) * bpb} for n in p.get("notes", [])]
    _stage_piano_roll_request({"action": "delete_notes", "notes": norm})
    return {"staged": True, "needs_keystroke": True}


def h_pianoroll_clear(p):
    _prepare_piano_roll(p["channel"], p.get("pattern"))
    _stage_piano_roll_request({"action": "clear"})
    return {"staged": True, "needs_keystroke": True}


def h_pianoroll_read(p):
    """The pyscript writes the current state file on every run. We return the last known state."""
    _prepare_piano_roll(p["channel"], p.get("pattern"))
    # Staging a no-op action so the pyscript refreshes the state file
    _stage_piano_roll_request({"action": "export_only"})
    state = _read_piano_roll_state()
    return {"staged": True, "needs_keystroke": True, "last_state": state}


def h_pianoroll_quantize(p):
    _prepare_piano_roll(p["channel"], p.get("pattern"))
    _stage_piano_roll_request({
        "action": "quantize",
        "grid": float(p.get("grid_bars", 0.25)) * _beats_per_bar(),
        "strength": float(p.get("strength", 1.0)),
    })
    return {"staged": True, "needs_keystroke": True}


def h_pianoroll_transpose(p):
    _prepare_piano_roll(p["channel"], p.get("pattern"))
    _stage_piano_roll_request({"action": "transpose", "semitones": int(p.get("semitones", 0))})
    return {"staged": True, "needs_keystroke": True}


def h_pianoroll_humanize(p):
    _prepare_piano_roll(p["channel"], p.get("pattern"))
    _stage_piano_roll_request({
        "action": "humanize",
        "timing_jitter": float(p.get("timing_jitter_bars", 0.02)) * _beats_per_bar(),
        "velocity_jitter": float(p.get("velocity_jitter", 0.1)),
    })
    return {"staged": True, "needs_keystroke": True}


def h_pianoroll_duplicate(p):
    _prepare_piano_roll(p["channel"], p.get("pattern"))
    bpb = _beats_per_bar()
    _stage_piano_roll_request({
        "action": "duplicate",
        "source_time": float(p["source_time_bars"]) * bpb,
        "length": float(p["length_bars"]) * bpb,
        "dest_time": float(p["dest_time_bars"]) * bpb,
    })
    return {"staged": True, "needs_keystroke": True}


# ----------------------------------------------------------------------------
# Handler table
# ----------------------------------------------------------------------------

_HANDLERS = {
    "channels.getStepParams": h_channels_get_step_params,
    "channels.setStepParam": h_channels_set_step_param,
    "channels.fillEachNSteps": h_channels_fill_steps,
    "patterns.move": h_patterns_move,
    "patterns.duplicateData": h_patterns_duplicate_data,
    "plugins.fpcPads": h_plugins_fpc_pads,
    # meta
    "meta.ping": h_meta_ping,
    "meta.info": h_meta_info,
    "meta.introspect": h_meta_introspect,
    # transport
    "transport.start": h_transport_start,
    "transport.stop": h_transport_stop,
    "transport.record": h_transport_record,
    "transport.status": h_transport_status,
    "transport.setPosition": h_transport_set_position,
    "transport.length": h_transport_length,
    "transport.setLoopMode": h_transport_set_loop_mode,
    "transport.setPlaybackSpeed": h_transport_set_playback_speed,
    "transport.setTempo": h_transport_set_tempo,
    "transport.tapTempo": h_transport_tap_tempo,
    "transport.setTimeSignature": h_transport_set_time_signature,
    "transport.toggleMetronome": h_transport_toggle_metronome,
    "transport.toggleCountdownBeforeRec": h_transport_toggle_countdown,
    "transport.recordingOptions": h_transport_recording_options,
    "transport.setRecordingOptions": h_transport_set_recording_options,
    "transport.jog": h_transport_jog,
    "transport.stepEdit": h_transport_step_edit,
    # patterns
    "patterns.count": h_patterns_count,
    "patterns.current": h_patterns_current,
    "patterns.list": h_patterns_list,
    "patterns.select": h_patterns_select,
    "patterns.create": h_patterns_create,
    "patterns.rename": h_patterns_rename,
    "patterns.setColor": h_patterns_set_color,
    "patterns.delete": h_patterns_delete,
    "patterns.clone": h_patterns_clone,
    "patterns.setLength": h_patterns_set_length,
    "patterns.clear": h_patterns_clear,
    "patterns.findByName": h_patterns_find_by_name,
    "patterns.jumpNext": h_patterns_jump_next,
    "patterns.jumpPrev": h_patterns_jump_prev,
    # channels
    "channels.count": h_channels_count,
    "channels.getSwing": h_channels_get_swing,
    "channels.setSwing": h_channels_set_swing,
    "channels.rerollLoopStarter": h_channels_reroll_loop_starter,
    "channels.info": h_channels_info,
    "channels.all": h_channels_all,
    "channels.selected": h_channels_selected,
    "channels.select": h_channels_select,
    "channels.setVolume": h_channels_set_volume,
    "channels.setPan": h_channels_set_pan,
    "channels.setPitch": h_channels_set_pitch,
    "channels.mute": h_channels_mute,
    "channels.solo": h_channels_solo,
    "channels.setName": h_channels_set_name,
    "channels.setColor": h_channels_set_color,
    "channels.routeToMixer": h_channels_route_to_mixer,
    "channels.triggerNote": h_channels_trigger_note,
    "channels.getGridBit": h_channels_get_grid_bit,
    "channels.setGridBit": h_channels_set_grid_bit,
    "channels.getStepSequence": h_channels_get_step_sequence,
    "channels.setStepSequence": h_channels_set_step_sequence,
    "channels.clearStepSequence": h_channels_clear_step_sequence,
    "channels.quickQuantize": h_channels_quick_quantize,
    # mixer
    "mixer.count": h_mixer_count,
    "mixer.trackInfo": h_mixer_track_info,
    "mixer.allTracks": h_mixer_all_tracks,
    "mixer.setVolume": h_mixer_set_volume,
    "mixer.setPan": h_mixer_set_pan,
    "mixer.mute": h_mixer_mute,
    "mixer.solo": h_mixer_solo,
    "mixer.arm": h_mixer_arm,
    "mixer.setName": h_mixer_set_name,
    "mixer.setColor": h_mixer_set_color,
    "mixer.colorValue": h_mixer_color_value,
    "mixer.setStereoSep": h_mixer_set_stereo_sep,
    "mixer.setSendLevel": h_mixer_set_send_level,
    "mixer.route": h_mixer_route,
    "mixer.slotCount": h_mixer_slot_count,
    "mixer.fxSlots": h_mixer_fx_slots,
    "mixer.setSlot": h_mixer_set_slot,
    "mixer.setSlotMix": h_mixer_set_slot_mix,
    "mixer.setSlotsEnabled": h_mixer_set_slots_enabled,
    "mixer.loadEffect": h_mixer_load_effect,
    "mixer.peaks": h_mixer_peaks,
    "mixer.checkpointTrack": h_mixer_checkpoint_track,
    "mixer.snapshot": h_mixer_snapshot,
    "mixer.setVolumeDb": h_mixer_set_volume_db,
    "mixer.select": h_mixer_select,
    "mixer.getEQ": h_mixer_get_eq,
    "mixer.setEQBand": h_mixer_set_eq_band,
    "mixer.linkChannelToTrack": h_mixer_link_channel,
    # plugins
    "plugins.isValid": h_plugins_is_valid,
    "plugins.name": h_plugins_name,
    "plugins.paramCount": h_plugins_param_count,
    "plugins.params": h_plugins_params,
    "plugins.getParam": h_plugins_get_param,
    "plugins.setParam": h_plugins_set_param,
    "plugins.setParamValue": h_plugins_set_param_value,
    "plugins.findParam": h_plugins_find_param,
    "plugins.presetCount": h_plugins_preset_count,
    "plugins.nextPreset": h_plugins_next_preset,
    "plugins.prevPreset": h_plugins_prev_preset,
    "plugins.setPreset": h_plugins_set_preset,
    "plugins.showEditor": h_plugins_show_editor,
    "plugins.listMixerTrack": h_plugins_list_mixer_track,
    # playlist
    "playlist.trackCount": h_playlist_count,
    "playlist.selectTool": h_playlist_select_tool,
    "playlist.trackInfo": h_playlist_track_info,
    "playlist.allTracks": h_playlist_all_tracks,
    "playlist.setTrackName": h_playlist_set_track_name,
    "playlist.setTrackColor": h_playlist_set_track_color,
    "playlist.muteTrack": h_playlist_mute_track,
    "playlist.soloTrack": h_playlist_solo_track,
    "playlist.listClips": h_playlist_list_clips,
    "playlist.placePattern": h_playlist_place_pattern,
    "playlist.deleteClip": h_playlist_delete_clip,
    "playlist.refresh": h_playlist_refresh,
    "playlist.listMarkers": h_playlist_list_markers,
    "playlist.addMarker": h_playlist_add_marker,
    "playlist.deleteMarker": h_playlist_delete_marker,
    # arrangement
    "arrangement.current": h_arr_current,
    "arrangement.list": h_arr_list,
    "arrangement.select": h_arr_select,
    "arrangement.jumpMarker": h_arr_jump_marker,
    "arrangement.selectionStatus": h_arr_selection_status,
    "arrangement.setSelection": h_arr_set_selection,
    "arrangement.clearSelection": h_arr_clear_selection,
    "arrangement.playTime": h_arr_play_time,
    # automation
    "automation.recordTempo": h_automation_record_tempo,
    "automation.recordChannelVolume": h_automation_record_channel_volume,
    "automation.recordChannelPan": h_automation_record_channel_pan,
    "automation.recordMixerVolume": h_automation_record_mixer_volume,
    "automation.recordPluginParam": h_automation_record_plugin_param,
    # project
    "project.snapshot": h_project_snapshot,
    "project.metadata": h_project_metadata,
    "project.new": h_project_new,
    "project.open": h_project_open,
    "project.save": h_project_save,
    "project.saveAs": h_project_save_as,
    "project.undo": h_project_undo,
    "project.loadStatus": h_project_load_status,
    "project.changedFlag": h_project_changed_flag,
    "project.redo": h_project_redo,
    "project.undoHistory": h_project_undo_history,
    "project.saveUndo": h_project_save_undo,
    "project.render": h_project_render,
    "project.version": h_project_version,
    # ui
    "ui.focusedWindow": h_ui_focused,
    "ui.showWindow": h_ui_show_window,
    "ui.hideWindow": h_ui_hide_window,
    "ui.hint": h_ui_hint,
    "ui.showPicker": h_ui_show_picker,
    "ui.openPianoRoll": h_ui_open_piano_roll,
    "ui.selectedChannel": h_ui_selected_channel,
    "ui.scrollToChannel": h_ui_scroll_to_channel,
    "ui.browserNavigate": h_ui_browser_navigate,
    "ui.browserSelect": h_ui_browser_select,
    "ui.snapMode": h_ui_snap_mode,
    # piano roll (stage)
    "pianoroll.addNotes": h_pianoroll_add_notes,
    "pianoroll.addChord": h_pianoroll_add_chord,
    "pianoroll.addArpeggio": h_pianoroll_add_arpeggio,
    "pianoroll.deleteNotes": h_pianoroll_delete_notes,
    "pianoroll.clear": h_pianoroll_clear,
    "pianoroll.read": h_pianoroll_read,
    "pianoroll.quantize": h_pianoroll_quantize,
    "pianoroll.transpose": h_pianoroll_transpose,
    "pianoroll.humanize": h_pianoroll_humanize,
    "pianoroll.duplicate": h_pianoroll_duplicate,
}


# ----------------------------------------------------------------------------
# FL Studio callbacks
# ----------------------------------------------------------------------------

def OnInit():
    global _started_at, _idle_calls, _midi_wakes, _last_id, _pending_response
    global _auto_state, _auto_since, _last_heartbeat, _SESSION_NONCE, _waiting_id
    try:
        _started_at = time.monotonic()
        _idle_calls = _midi_wakes = 0
        _pending_response = _waiting_id = None
        del _auto_jobs[:]
        _auto_state = None
        _auto_since = 0.0
        _last_heartbeat = float("-inf")
        _SESSION_NONCE = _new_session_nonce()
        # Suppress any command left by a previous controller session.
        old_id = _read_command().get("id")
        if type(old_id) is int:
            _last_id = max(_last_id, old_id)
        _write_heartbeat(force=True)
        _log("bridge %s ready in %s" % (BRIDGE_VERSION, SCRIPT_DIR))
    except Exception as e:
        _log("initialization failed: %s" % e)


def OnDeInit():
    try:
        _write_heartbeat(force=True, stopped=True)
        _log("bridge stopped")
    except Exception as e:
        _log("deinitialization failed: %s" % e)


def OnIdle():
    global _idle_calls
    try:
        _idle_calls += 1
        _run_bridge_tick()
    except Exception as e:
        _log("idle callback failed: %s" % e)


_PROJECT_LOAD_STATES = (("PL_Start", 0, "start"), ("PL_LoadOk", 100, "loaded"),
                        ("PL_LoadError", 101, "error"))


def OnProjectLoad(status):
    global _LAST_PROJECT_LOAD, _last_heartbeat
    try:
        status = int(status)
        state = "unknown"
        for name, default, label in _PROJECT_LOAD_STATES:
            if status == getattr(midi, name, default):
                state = label
                break
        _LAST_PROJECT_LOAD = {
            "status": status,
            "state": state,
            "ok": status == getattr(midi, "PL_LoadOk", 100),
            "ts": time.time(),
        }
        _last_heartbeat = float("-inf")   # publish it in the next heartbeat
        _write_heartbeat(force=True)
    except Exception as e:
        _log("project load callback failed: %s" % e)


def _is_note_message(status):
    return 0x80 <= (status or 0) <= 0x9F


def OnMidiMsg(event):
    global _midi_wakes
    try:
        if event.status == WAKE_STATUS and event.data1 == WAKE_CONTROLLER and 1 <= event.data2 <= 127:
            event.handled = True
            _midi_wakes += 1
            _run_bridge_tick()
        elif _STEP_EDIT_PASSTHROUGH is not None and _is_note_message(event.status):
            # True: leave notes unhandled so FL routes them into the Step Edit cursor.
            # False (transport_step_edit(passthrough_notes=False)): swallow them.
            # None (default): untouched, so shared ports keep working.
            event.handled = not _STEP_EDIT_PASSTHROUGH
    except Exception as e:
        _log("MIDI callback failed: %s" % e)
