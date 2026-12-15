"""Find and answer FL Studio's modal dialogs and trigger Piano Roll scripts (Windows & macOS).

FL's Python API can't see or close modal dialogs, yet while one is open every
edit fails with "Operation unsafe at current time". The one the MCP itself
triggers is the record prompt: arming Record asks "What would you like to
record?" unless the user ticked "Don't show this in the future". This module
lets the automation tools answer it (via Win32 on Windows or System Events /
Accessibility on macOS) and lets errors name the dialog in the way.

Everything here is best effort and returns empty results on unsupported platforms.
"""

from __future__ import annotations

import logging
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

log = logging.getLogger("fl_studio_mcp.fl_windows")

MAIN_FORM_CLASS = "TFruityLoopsMainForm"
DIALOG_CLASS = "TMsgForm"
BUTTON_CLASS = "TQuickFocusBtn"
RECORD_PROMPT_TITLE = "Recording"
# Buttons of the record prompt, top to bottom (FL 2024-2026). The buttons carry
# no window text, so the order is how they are told apart.
RECORD_PROMPT_CHOICES = (
    "Audio, into the Edison audio editor/recorder",
    "Audio, into the playlist as an audio clip",
    "Notes and automation",
    "Everything",
    "Show me some more help",
)
NOTES_AND_AUTOMATION = 2

WM_CLOSE = 0x0010
FILE_DIALOG_CLASS = "#32770"   # Windows common dialogs (FL's Save as / Open)
WM_LBUTTONDOWN = 0x0201
WM_LBUTTONUP = 0x0202
MK_LBUTTON = 0x0001
MAC_FL_BUNDLE_ID = "com.image-line.flstudio"
MAC_ACCESSIBILITY_SETTINGS_URL = (
    "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility"
)
_MAC_MODAL_TITLES = ("Recording", "Confirm", "Warning", "Error", "Save changes")


def macos_accessibility_trusted() -> bool:
    """Return True when running on macOS and Accessibility (AX) permission is granted."""
    if sys.platform != "darwin":
        return False
    try:
        import ctypes

        app_services = ctypes.CDLL(
            "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
        )
        fn = app_services.AXIsProcessTrusted
        fn.argtypes = []
        fn.restype = ctypes.c_bool
        return bool(fn())
    except (OSError, AttributeError):
        return False


def _mac_open_dialogs() -> list[str]:
    if not macos_accessibility_trusted():
        return []
    title_checks = " or ".join(f'wName is "{t}"' for t in _MAC_MODAL_TITLES)
    script = f"""
tell application "System Events"
    set matches to (application processes whose bundle identifier is "{MAC_FL_BUNDLE_ID}")
    if (count of matches) is 0 then return ""
    set fl to item 1 of matches
    set outLines to {{}}
    repeat with w in (windows of fl)
        try
            set wName to ""
            try
                set rawName to name of w
                if rawName is not missing value then set wName to rawName as text
            end try
            set wSub to ""
            try
                set rawSub to value of attribute "AXSubrole" of w
                if rawSub is not missing value then set wSub to rawSub as text
            end try
            if wName is not "" then
                if wSub is "AXSheet" or wSub is "AXSystemDialog" or {title_checks} then
                    set end of outLines to wName
                end if
            end if
            try
                repeat with sh in (sheets of w)
                    set sName to ""
                    try
                        set rawS to name of sh
                        if rawS is not missing value then set sName to rawS as text
                    end try
                    if sName is "" then set sName to "Sheet"
                    set end of outLines to sName
                end repeat
            end try
        end try
    end repeat
    set AppleScript's text item delimiters to linefeed
    return outLines as text
end tell
"""
    try:
        res = subprocess.run(["/usr/bin/osascript", "-e", script], capture_output=True, text=True, timeout=1.5)
    except (OSError, subprocess.TimeoutExpired):
        return []
    if res.returncode != 0:
        return []
    return [line.strip() for line in res.stdout.splitlines() if line.strip()]


def _mac_answer_record_prompt(choice: int = NOTES_AND_AUTOMATION, wait: float = 1.0) -> str | None:
    if not 0 <= choice < len(RECORD_PROMPT_CHOICES):
        return None
    if not macos_accessibility_trusted():
        return None
    label = RECORD_PROMPT_CHOICES[choice]
    one_based = choice + 1
    expected_count = len(RECORD_PROMPT_CHOICES)
    script = f"""
on run argv
    set wantLabel to item 1 of argv
    tell application "System Events"
        set matches to (application processes whose bundle identifier is "{MAC_FL_BUNDLE_ID}")
        if (count of matches) is 0 then return "no_fl"
        set fl to item 1 of matches
        repeat with w in (windows of fl)
            try
                set wName to ""
                try
                    set rawN to name of w
                    if rawN is not missing value then set wName to rawN as text
                end try
                if wName is "{RECORD_PROMPT_TITLE}" then
                    set rawBtns to (every button of w)
                    set candBtns to {{}}
                    set candYs to {{}}
                    repeat with b in rawBtns
                        set bSub to ""
                        try
                            set rawSub to value of attribute "AXSubrole" of b
                            if rawSub is not missing value then set bSub to rawSub as text
                        end try
                        if bSub is not "AXCloseButton" and bSub is not "AXMinimizeButton" and bSub is not "AXZoomButton" and bSub is not "AXFullScreenButton" then
                            set bTitle to ""
                            try
                                set rawT to title of b
                                if rawT is not missing value then set bTitle to rawT as text
                            end try
                            set bDesc to ""
                            try
                                set rawD to description of b
                                if rawD is not missing value then set bDesc to rawD as text
                            end try
                            if (bTitle contains wantLabel) or (bDesc contains wantLabel) then
                                click b
                                return "clicked"
                            end if
                            set byPos to 0
                            try
                                set byPos to item 2 of (position of b)
                            end try
                            set end of candBtns to b
                            set end of candYs to byPos
                        end if
                    end repeat
                    if (count of candBtns) is {expected_count} then
                        -- Selection-sort candidate buttons top-to-bottom by Y coordinate
                        set n to count of candBtns
                        repeat with i from 1 to (n - 1)
                            repeat with j from (i + 1) to n
                                if (item j of candYs) < (item i of candYs) then
                                    set tmpY to item i of candYs
                                    set item i of candYs to item j of candYs
                                    set item j of candYs to tmpY
                                    set tmpB to item i of candBtns
                                    set item i of candBtns to item j of candBtns
                                    set item j of candBtns to tmpB
                                end if
                            end repeat
                        end repeat
                        click item {one_based} of candBtns
                        return "clicked"
                    end if
                    return "unexpected_layout"
                end if
            end try
        end repeat
        return "none"
    end tell
end run
"""
    deadline = time.monotonic() + max(0.0, wait)
    while True:
        try:
            res = subprocess.run(
                ["/usr/bin/osascript", "-e", script, "--", label],
                capture_output=True,
                text=True,
                timeout=2.0,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        if res.returncode != 0:
            return None
        status = res.stdout.strip()
        if status == "clicked":
            return label
        if status in {"no_fl", "unexpected_layout"}:
            return None
        if time.monotonic() >= deadline:
            return None
        time.sleep(0.1)


_USER32_CACHE = None


def _user32():
    global _USER32_CACHE
    if sys.platform != "win32":
        return None
    if _USER32_CACHE is not None:
        return _USER32_CACHE
    import ctypes
    from ctypes import wintypes

    u = ctypes.WinDLL("user32", use_last_error=True)
    u.IsWindowVisible.argtypes = [wintypes.HWND]
    u.IsWindowVisible.restype = wintypes.BOOL
    u.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    u.GetClassNameW.restype = ctypes.c_int
    u.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    u.GetWindowTextW.restype = ctypes.c_int
    u.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    u.GetWindowThreadProcessId.restype = wintypes.DWORD
    u.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    u.GetWindowRect.restype = wintypes.BOOL
    u.GetParent.argtypes = [wintypes.HWND]
    u.GetParent.restype = wintypes.HWND
    u.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    u.PostMessageW.restype = wintypes.BOOL
    u.EnumWindows.argtypes = [ctypes.c_void_p, wintypes.LPARAM]
    u.EnumWindows.restype = wintypes.BOOL
    u.EnumChildWindows.argtypes = [wintypes.HWND, ctypes.c_void_p, wintypes.LPARAM]
    u.EnumChildWindows.restype = wintypes.BOOL
    _USER32_CACHE = u
    return u


_TITLE_BUFFER_CHARS = 1024


def _windows(user32, parent=None) -> list[tuple[int, str, str, int]]:
    """(hwnd, class, title, pid) of visible top-level windows, or of `parent`'s children."""
    import ctypes
    from ctypes import wintypes

    found: list[tuple[int, str, str, int]] = []
    proto = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def collect(hwnd, _):
        if parent is None and not user32.IsWindowVisible(hwnd):
            return True
        cls = ctypes.create_unicode_buffer(128)
        # Long project paths in FL's caption overflow 256 characters.
        title = ctypes.create_unicode_buffer(_TITLE_BUFFER_CHARS)
        pid = wintypes.DWORD()
        user32.GetClassNameW(hwnd, cls, 128)
        user32.GetWindowTextW(hwnd, title, _TITLE_BUFFER_CHARS)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        found.append((int(hwnd or 0), cls.value, title.value, pid.value))
        return True

    callback = proto(collect)
    cb_ptr = ctypes.cast(callback, ctypes.c_void_p)
    if parent is None:
        user32.EnumWindows(cb_ptr, 0)
    else:
        user32.EnumChildWindows(parent, cb_ptr, 0)
    return found


def _fl_dialogs(user32) -> list[tuple[int, str]]:
    windows = _windows(user32)
    fl_pids = {pid for _, cls, _, pid in windows if cls == MAIN_FORM_CLASS}
    return [(hwnd, title) for hwnd, cls, title, pid in windows
            if cls == DIALOG_CLASS and pid in fl_pids]


def open_dialogs() -> list[str]:
    """Titles of the modal dialogs FL Studio is showing right now."""
    if sys.platform == "darwin":
        return _mac_open_dialogs()
    user32 = _user32()
    if user32 is None:
        return []
    try:
        return [title for _, title in _fl_dialogs(user32)]
    except Exception:
        log.debug("could not list FL dialogs", exc_info=True)
        return []


def _click(user32, hwnd: int) -> None:
    import ctypes
    from ctypes import wintypes

    rect = wintypes.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(rect))
    x, y = (rect.right - rect.left) // 2, (rect.bottom - rect.top) // 2
    lparam = ((y & 0xFFFF) << 16) | (x & 0xFFFF)
    user32.PostMessageW(hwnd, WM_LBUTTONDOWN, MK_LBUTTON, lparam)
    user32.PostMessageW(hwnd, WM_LBUTTONUP, 0, lparam)


def answer_record_prompt(choice: int = NOTES_AND_AUTOMATION, wait: float = 1.0) -> str | None:
    """Answer FL's "What would you like to record?" prompt if it appears within `wait` s.

    Returns the label of the button clicked, or None when no prompt showed up."""
    if not 0 <= choice < len(RECORD_PROMPT_CHOICES):
        return None
    if sys.platform == "darwin":
        return _mac_answer_record_prompt(choice=choice, wait=wait)
    user32 = _user32()
    if user32 is None:
        return None
    deadline = time.monotonic() + wait
    try:
        while True:
            for hwnd, title in _fl_dialogs(user32):
                if title != RECORD_PROMPT_TITLE:
                    continue
                buttons = sorted(
                    (_top(user32, child), child)
                    for child, cls, _, _ in _windows(user32, hwnd) if cls == BUTTON_CLASS
                )
                if len(buttons) != len(RECORD_PROMPT_CHOICES):
                    log.warning("FL's record prompt has %d buttons, expected %d; not answering",
                                len(buttons), len(RECORD_PROMPT_CHOICES))
                    return None
                _click(user32, buttons[choice][1])
                return RECORD_PROMPT_CHOICES[choice]
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.05)
    except Exception:
        log.debug("could not answer FL's record prompt", exc_info=True)
        return None


def _top(user32, hwnd: int) -> int:
    import ctypes
    from ctypes import wintypes

    rect = wintypes.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(rect))
    return rect.top


# --- Running a piano-roll script -------------------------------------------
#
# FL's API can't run a piano-roll script, and "Run last script again"
# (Ctrl+Alt+Y) only works after the user ran the script once in this session.
# FL keeps no "last script" across restarts. So we open the piano roll's Tools
# menu (the wrench on its caption bar) with a posted click and pick the script
# with posted arrow keys. FL's popup menu follows the real mouse cursor and
# ignores the coordinates of posted mouse messages, but it reads posted keys.
# Nothing here moves the cursor or brings FL to the foreground.
#
# The menu is one list in two columns: the built-in tools, then the Scripts
# column, which ends with every .pyscript from FL's own folder and the user's,
# sorted by name. Up from no selection wraps to the last item, so a script's
# position counted from the end selects it no matter how long the built-in
# part is, or whether "Run last script again" is enabled.

PIANO_ROLL_FORM_CLASS = "TEventEditForm"
PIANO_ROLL_TITLE = "Piano roll"
CAPTION_CLASS = "TNewCaption"
POPUP_MENU_CLASS = "TQuickPopupMenuWindow"
# The Tools icon on the piano roll's caption bar, and the bar's height, at 100 %
# display scaling (FL 2026).
TOOLS_ICON = (33, 11)
CAPTION_HEIGHT = 23
SYSTEM_SCRIPTS = ("System", "Config", "Piano roll scripts")
WM_MOUSEMOVE = 0x0200
WM_KEYDOWN = 0x0100
WM_KEYUP = 0x0101
VK_RETURN = 0x0D
VK_ESCAPE = 0x1B
VK_UP = 0x26


def script_steps_from_end(script: str, names) -> int | None:
    """Up presses that select `script` in the Tools menu, given every script name
    FL lists (without the .pyscript extension). None when it isn't listed."""
    ordered = sorted(name.casefold() for name in names)
    key = script.casefold()
    if ordered.count(key) != 1:
        return None
    return len(ordered) - ordered.index(key)


def piano_roll_scripts(*folders) -> list[str]:
    """Names of the .pyscript files in `folders`, as FL's Tools menu lists them."""
    from pathlib import Path

    names = []
    for folder in folders:
        try:
            root = Path(folder)
            names.extend(p.stem for p in root.glob("*.pyscript") if p.is_file())
            for child in root.iterdir():
                if child.is_dir():
                    # FL 26.1.7 promotes a single direct script. Other populated
                    # categories precede the alphabetic list, outside our Up count.
                    scripts = list(child.glob("*.pyscript"))
                    if len(scripts) == 1 and scripts[0].is_file() and not any(
                        sub.is_dir() and any(sub.rglob("*.pyscript")) for sub in child.iterdir()
                    ):
                        names.append(scripts[0].stem)
        except OSError:
            continue
    return names


def _process_dir(pid: int):
    import ctypes
    from ctypes import wintypes
    from pathlib import Path

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)
    ]
    kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL

    handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return None
    try:
        size = wintypes.DWORD(1024)
        buf = ctypes.create_unicode_buffer(size.value)
        if not kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
            return None
        return Path(buf.value).parent
    finally:
        kernel32.CloseHandle(handle)


def _rect(user32, hwnd: int) -> tuple[int, int, int, int]:
    import ctypes
    from ctypes import wintypes

    rect = wintypes.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(rect))
    return rect.left, rect.top, rect.right, rect.bottom


def _post_keys(user32, hwnd: int, keys) -> None:
    for vk in keys:
        user32.PostMessageW(hwnd, WM_KEYDOWN, vk, 0x00000001)
        user32.PostMessageW(hwnd, WM_KEYUP, vk, 0xC0000001)


def _popup_menus(user32, pids) -> set[int]:
    return {hwnd for hwnd, cls, _, pid in _windows(user32)
            if cls == POPUP_MENU_CLASS and pid in pids}


def _find_piano_roll(user32, mains) -> int | None:
    for main in mains:
        for hwnd, cls, title, _ in _windows(user32, main):
            if (cls == PIANO_ROLL_FORM_CLASS and title.startswith(PIANO_ROLL_TITLE)
                    and user32.IsWindowVisible(hwnd)):
                return hwnd
    return None


def _mac_piano_roll_script(script_name: str = "ComposeWithLLM", *, timeout: float = 8.0) -> dict:
    """Trigger a Piano Roll script on macOS.

    When Accessibility (AX) permission is granted, first attempts a bounded,
    batch-filtered named menu lookup (Tools -> Scripts -> ``<script_stem>``)
    through System Events. Falls back to ``Cmd+Opt+Y`` (repeat last script)
    within the time/node budget when FL's AX hierarchy does not expose the named
    menu item.
    """
    raw_clean = str(script_name or "ComposeWithLLM").replace("\x00", "").strip()
    if raw_clean.casefold().endswith(".pyscript"):
        clean_stem = raw_clean[:-len(".pyscript")] or "ComposeWithLLM"
    else:
        clean_stem = raw_clean or "ComposeWithLLM"

    eff_timeout = max(2.0, float(timeout))
    ax_budget_sec = max(1, int(eff_timeout) - 1)
    ax_trusted = macos_accessibility_trusted()
    manual_hint = f"Open FL Studio's Piano Roll and run Tools > Scripts > {clean_stem}."
    script = f"""
global axStart, axVisited, axBudgetSec, axMaxNodes

on axWithinBudget()
    if axVisited >= axMaxNodes then return false
    if ((current date) - axStart) >= axBudgetSec then return false
    return true
end axWithinBudget

on clickNamedScriptInMenu(targetMenu, targetStem, depthLeft)
    if depthLeft <= 0 or not my axWithinBudget() then return false
    set axVisited to axVisited + 1
    tell application "System Events"
        try
            set directHits to (every menu item of targetMenu whose name is targetStem or name is (targetStem & ".pyscript"))
            if (count of directHits) > 0 then
                click item 1 of directHits
                return true
            end if
        end try
        if depthLeft <= 1 or not my axWithinBudget() then return false
        try
            set subItems to (every menu item of targetMenu whose (count of menus) > 0)
        on error
            return false
        end try
        repeat with mi in subItems
            if not my axWithinBudget() then return false
            set axVisited to axVisited + 1
            try
                if my clickNamedScriptInMenu(menu 1 of mi, targetStem, depthLeft - 1) then return true
            end try
        end repeat
    end tell
    return false
end clickNamedScriptInMenu

on run argv
    set scriptName to item 1 of argv
    set tryAx to item 2 of argv
    set axStart to (current date)
    set axVisited to 0
    set axBudgetSec to {ax_budget_sec}
    set axMaxNodes to 40
    tell application "System Events"
        set matches to (application processes whose bundle identifier is "{MAC_FL_BUNDLE_ID}")
        if (count of matches) is 0 then error "FL Studio is not running"
        set fl to item 1 of matches
        if not frontmost of fl then error "FL Studio is not frontmost"
        if tryAx is "1" then
            try
                set mbItems to every menu bar item of menu bar 1 of fl
                repeat with mbi in mbItems
                    if not my axWithinBudget() then exit repeat
                    set mbiName to ""
                    try
                        set rawMbi to name of mbi
                        if rawMbi is not missing value then set mbiName to rawMbi as text
                    end try
                    if mbiName is "Tools" or mbiName is "Scripts" or mbiName contains "Piano" then
                        try
                            if (count of menus of mbi) > 0 then
                                if my clickNamedScriptInMenu(menu 1 of mbi, scriptName, 2) then return "ax_menu_named"
                            end if
                        end try
                    end if
                end repeat
            end try
            try
                if my axWithinBudget() then
                    repeat with w in (windows of fl)
                        if not my axWithinBudget() then exit repeat
                        set wName to ""
                        try
                            set rawW to name of w
                            if rawW is not missing value then set wName to rawW as text
                        end try
                        if wName contains "Piano roll" then
                            try
                                repeat with m in (every menu of w)
                                    if not my axWithinBudget() then exit repeat
                                    if my clickNamedScriptInMenu(m, scriptName, 2) then return "ax_menu_named"
                                end repeat
                            end try
                            try
                                repeat with mb in (every menu button of w)
                                    if not my axWithinBudget() then exit repeat
                                    if (count of menus of mb) > 0 then
                                        if my clickNamedScriptInMenu(menu 1 of mb, scriptName, 2) then return "ax_menu_named"
                                    end if
                                end repeat
                            end try
                        end if
                    end repeat
                end if
            end try
        end if
        tell fl to keystroke "y" using {{command down, option down}}
        return "hotkey"
    end tell
end run
"""
    try:
        result = subprocess.run(
            ["/usr/bin/osascript", "-e", script, "--", clean_stem, "1" if ax_trusted else "0"],
            capture_output=True,
            text=True,
            timeout=eff_timeout,
        )
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "reason": "macOS did not answer the shortcut request. Check for a System Events permission prompt.",
            "method": "manual_required",
            "deterministic": False,
            "script_name": clean_stem,
            "ax_checked": ax_trusted,
            "manual_hint": manual_hint,
        }
    except (OSError, ValueError):
        return {
            "ok": False,
            "reason": f"Could not start macOS shortcut automation. Run {clean_stem} from the Piano Roll Tools menu.",
            "method": "manual_required",
            "deterministic": False,
            "script_name": clean_stem,
            "ax_checked": ax_trusted,
            "manual_hint": manual_hint,
        }
    if result.returncode:
        stderr = result.stderr.casefold()
        if any(reason in stderr for reason in ("assistive access", "accessibility", "not allowed to send keystrokes",
                                               "-25211", "(1002)")):
            reason = (
                "Allow Accessibility for the calling app in System Settings > Privacy & Security "
                f"({MAC_ACCESSIBILITY_SETTINGS_URL}), then retry with FL Studio frontmost."
            )
        elif any(reason in stderr for reason in ("not running", "invalid index", "can't get", "can’t get",
                                                 "process not found", "-1719")):
            reason = "Open FL Studio and its Piano Roll, then retry the shortcut."
        elif "-1743" in stderr or "not authorized to send apple events" in stderr:
            reason = "Allow the calling app to control System Events in System Settings > Privacy & Security > Automation."
        elif "not frontmost" in stderr:
            reason = "Bring FL Studio to the front and open the target Piano Roll."
        else:
            reason = f"macOS could not trigger the Piano Roll shortcut. Run {clean_stem} from the Tools menu."
        return {
            "ok": False,
            "reason": reason,
            "method": "manual_required",
            "deterministic": False,
            "script_name": clean_stem,
            "ax_checked": ax_trusted,
            "manual_hint": manual_hint,
        }
    stdout = result.stdout.strip()
    if stdout in ("ax_menu_named", "menu"):
        return {
            "ok": True,
            "trigger": "menu",
            "method": "ax_menu_named",
            "deterministic": True,
            "script_name": clean_stem,
            "ax_checked": True,
            "manual_hint": manual_hint,
        }
    return {
        "ok": True,
        "trigger": "hotkey",
        "method": "hotkey_last_script",
        "deterministic": False,
        "script_name": clean_stem,
        "ax_checked": ax_trusted,
        "manual_hint": (
            "Fallback Cmd+Opt+Y repeats FL's last Piano Roll script. If another script ran last, "
            + manual_hint
        ),
    }


def run_piano_roll_script(script: str, user_folder, wait: float = 1.5) -> dict:
    """Run a piano-roll script from the open piano roll's Tools menu.

    Returns {"ok": True, "steps": n} once Enter was posted on the script's menu
    item, or {"ok": False, "reason": ...}. It doesn't wait for the script to run.
    """
    if sys.platform == "darwin":
        return _mac_piano_roll_script(script, timeout=max(2.0, float(wait)))
    user32 = _user32()
    if user32 is None:
        return {"ok": False, "reason": "automatic triggering unavailable on this platform"}
    try:
        windows = _windows(user32)
        mains = [(hwnd, pid) for hwnd, cls, _, pid in windows if cls == MAIN_FORM_CLASS]
        if not mains:
            return {"ok": False, "reason": "FL Studio's window was not found"}
        pids = {pid for _, pid in mains}
        deadline = time.monotonic() + wait
        form = _find_piano_roll(user32, [hwnd for hwnd, _ in mains])
        while form is None and time.monotonic() < deadline:
            time.sleep(0.05)
            form = _find_piano_roll(user32, [hwnd for hwnd, _ in mains])
        if form is None:
            return {"ok": False, "reason": "no piano roll is open"}

        from .paths import fl_install_dir, user_data_dir
        exe_dir = _process_dir(mains[0][1]) or fl_install_dir()
        sys_scripts = exe_dir.joinpath(*SYSTEM_SCRIPTS) if exe_dir else None
        if sys_scripts is None or not sys_scripts.is_dir():
            return {"ok": False, "reason": "could not locate FL Studio's built-in Piano roll scripts folder; refusing to guess menu offset"}
        folders = [user_folder, sys_scripts, user_data_dir() / "Downloads" / "Piano roll scripts"]
        names = piano_roll_scripts(*folders)
        if sum(name.casefold() == script.casefold() for name in names) > 1:
            return {"ok": False, "ambiguous": True, "reason": f"Multiple menu entries named {script}"}
        steps = script_steps_from_end(script, names)
        if steps is None:
            return {"ok": False, "reason": f"{script}.pyscript is not in {folders}"}

        captions = sorted(
            (_rect(user32, hwnd)[1], hwnd) for hwnd, cls, _, _ in _windows(user32, form)
            if cls == CAPTION_CLASS and int(user32.GetParent(hwnd) or 0) == int(form)
        )
        if not captions:
            return {"ok": False, "reason": "the piano roll's caption bar was not found"}
        caption = captions[0][1]
        left, top, _, bottom = _rect(user32, caption)
        scale = (bottom - top) / CAPTION_HEIGHT or 1.0
        x, y = round(TOOLS_ICON[0] * scale), round(TOOLS_ICON[1] * scale)
        lparam = ((y & 0xFFFF) << 16) | (x & 0xFFFF)

        for menu in _popup_menus(user32, pids):  # a menu left open would take the keys
            _post_keys(user32, menu, [VK_ESCAPE])
        before = _popup_menus(user32, pids)
        user32.PostMessageW(caption, WM_MOUSEMOVE, 0, lparam)
        user32.PostMessageW(caption, WM_LBUTTONDOWN, MK_LBUTTON, lparam)
        user32.PostMessageW(caption, WM_LBUTTONUP, 0, lparam)
        menu = None
        menu_deadline = time.monotonic() + 1.0
        while menu is None and time.monotonic() < menu_deadline:
            opened = _popup_menus(user32, pids) - before
            menu = next(iter(opened)) if opened else None
            if menu is None:
                time.sleep(0.02)
        if menu is None:
            return {"ok": False, "reason": "the piano roll's Tools menu did not open"}
        _post_keys(user32, menu, [VK_UP] * steps + [VK_RETURN])
        return {"ok": True, "steps": steps}
    except Exception as exc:
        log.debug("could not run %s from the piano roll", script, exc_info=True)
        return {"ok": False, "reason": f"{type(exc).__name__}: {exc}"}


# --- Main window, Save-as dialog and reopening a project -----------------------


def _mac_main_window_title() -> str | None:
    if not macos_accessibility_trusted():
        return None
    script = f"""
tell application "System Events"
    set matches to (application processes whose bundle identifier is "{MAC_FL_BUNDLE_ID}")
    if (count of matches) is 0 then return ""
    set fl to item 1 of matches
    set wName to ""
    try
        set mainWin to value of attribute "AXMainWindow" of fl
        set wName to name of mainWin
    end try
    if wName is missing value or wName is "" then
        try
            set wName to name of window 1 of fl
        end try
    end if
    if wName is missing value then return ""
    return wName as text
end tell
"""
    try:
        res = subprocess.run(["/usr/bin/osascript", "-e", script], capture_output=True, text=True, timeout=1.5)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if res.returncode != 0:
        return None
    title = res.stdout.strip()
    return title or None


def fl_main_window_title() -> str | None:
    """Caption of FL Studio's main window (it names the open project), or None.

    Windows reads the `TFruityLoopsMainForm` window; macOS asks System Events
    (needs Accessibility); other platforms return None."""
    if sys.platform == "darwin":
        return _mac_main_window_title()
    user32 = _user32()
    if user32 is None:
        return None
    try:
        for _hwnd, cls, title, _pid in _windows(user32):
            if cls == MAIN_FORM_CLASS:
                return title or None
    except Exception:
        log.debug("could not read FL's main window title", exc_info=True)
    return None


def _fl_file_dialogs(user32) -> list[int]:
    windows = _windows(user32)
    fl_pids = {pid for _, cls, _, pid in windows if cls == MAIN_FORM_CLASS}
    # Message boxes and plugins can share both #32770 and a "Save" caption.
    # Require the shell file picker as well, and leave Open/unknown dialogs alone.
    titles = {"save", "save as", "save project", "save project as", "export", "export as", "export project"}
    matches = []
    for hwnd, cls, title, pid in windows:
        if cls != FILE_DIALOG_CLASS or pid not in fl_pids or title.strip().casefold() not in titles:
            continue
        if any(child_cls in {"DUIViewWndClassName", "SHELLDLL_DefView"}
               for _, child_cls, _, _ in _windows(user32, hwnd)):
            matches.append(hwnd)
    return matches


def dismiss_save_as_dialog(wait: float = 0.5) -> bool:
    """Cancel a Windows file dialog (FL's "Save as") if one shows up within `wait` s.

    Post WM_CLOSE once and verify that the matching dialog disappears within
    the wait budget. Leave ambiguous matches alone. Windows only."""
    if sys.platform != "win32":
        return False
    user32 = _user32()
    if user32 is None:
        return False
    deadline = time.monotonic() + max(0.0, float(wait))
    try:
        target = None
        while True:
            if target is None:
                dialogs = _fl_file_dialogs(user32)
                if len(dialogs) > 1:
                    return False
                if dialogs:
                    target = dialogs[0]
                    if not user32.PostMessageW(target, WM_CLOSE, 0, 0):
                        return False
            if target is not None and not user32.IsWindowVisible(target):
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            time.sleep(min(0.05, remaining))
    except Exception:
        log.debug("could not dismiss FL's save dialog", exc_info=True)
        return False


def _mac_app_name(exe: Path | None) -> str:
    """`FL Studio 2025` from `/Applications/FL Studio 2025.app/Contents/MacOS/OsxFL`."""
    if exe is not None:
        for parent in exe.parents:
            if parent.suffix == ".app":
                return parent.stem
    return "FL Studio"


def _mac_running_fl_app() -> str | None:
    """Bundle path of the FL Studio app that is running now (`/Applications/FL Studio 2025.app`), or None."""
    try:
        proc = subprocess.run(["ps", "-axo", "comm="], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return None
    for line in (proc.stdout or "").splitlines():
        exe = line.strip()
        if "/Contents/MacOS/" not in exe:
            continue
        bundle = exe.split("/Contents/MacOS/", 1)[0]
        if bundle.endswith(".app") and Path(bundle).stem.casefold().startswith("fl studio"):
            return bundle
    return None


def _confirm_project_load(since: float, timeout: float) -> bool | None:
    """True/False once the bridge reports an `OnProjectLoad` success/error newer than `since`
    (epoch seconds), None when none arrives within `timeout` seconds."""
    from .bridge_client import get_client

    deadline = time.monotonic() + max(0.0, timeout)
    try:
        client = get_client()
    except Exception:
        log.debug("no bridge client for load confirmation", exc_info=True)
        return None
    while True:
        try:
            res = client.call("project.loadStatus")
        except Exception:  # bridge busy loading, still starting, or an older bridge
            res = None
        last = res.get("last_project_load") if isinstance(res, dict) else None
        ts = last.get("ts") if isinstance(last, dict) else None
        if isinstance(ts, (int, float)) and not isinstance(ts, bool) and ts > since:
            if last.get("ok") is True or last.get("state") == "loaded":
                return True
            if last.get("state") == "error":
                return False
        if time.monotonic() >= deadline:
            return None
        time.sleep(0.25)


def reopen_project_in_fl(flp_path: str | Path, *, wait_load_sec: float = 0.0,
                         confirm_load_sec: float = 0.0) -> dict[str, Any]:
    """Ask FL Studio to open `flp_path` without spawning a duplicate Windows instance.

    macOS sends an `odoc` Apple Event via `open -a` to the FL Studio app that is
    running (else the newest installed one), checking its exit status.
    On Windows, invoking `FL64.exe <path>` launches a *second* FL instance when FL is
    already running (breaking bridge file arbitration and process loopback), so this
    refuses with a clear File > Recent files hint while FL is open and only launches a
    detached `FL64.exe` when no FL instance is running. With `wait_load_sec` > 0, polls
    the main window title for an exact project filename match for up to 120 s.

    A successful answer only means the reopen was *requested* (`reload_requested`).
    With `confirm_load_sec` > 0 (max 120 s), polls the bridge's `project.loadStatus`
    for an `OnProjectLoad` newer than the request: `load_confirmed` is True (loaded),
    False (FL reported a load error) or None (no confirmation in time).
    Raises ValueError when the path isn't an existing .flp file or a wait is invalid."""
    import math

    p = Path(flp_path).expanduser()
    if p.suffix.lower() != ".flp":
        raise ValueError("flp_path must end with .flp")
    try:
        p = p.resolve()
    except OSError:
        pass
    if not p.is_file():
        raise ValueError(f"Project file not found: {p}")
    if isinstance(wait_load_sec, bool) or not isinstance(wait_load_sec, (int, float)) or not math.isfinite(wait_load_sec):
        raise ValueError("wait_load_sec must be a finite number of seconds")
    wait = min(max(0.0, float(wait_load_sec)), 120.0)
    if (isinstance(confirm_load_sec, bool) or not isinstance(confirm_load_sec, (int, float))
            or not math.isfinite(confirm_load_sec)):
        raise ValueError("confirm_load_sec must be a finite number of seconds")
    confirm = min(max(0.0, float(confirm_load_sec)), 120.0)
    requested_at = time.time()

    from . import fl_render, flp_transaction

    if sys.platform == "darwin":
        # Target the FL that is running: `open -a "FL Studio"` would pick the newest
        # installed version and could launch a second FL next to the one with the bridge.
        app = _mac_running_fl_app() or _mac_app_name(fl_render.executable())
        cmd = ["open", "-a", app, str(p)]
        name = Path(app).stem if app.endswith(".app") else app
        note = f"Sent an open-document request to {name}; FL may ask to save the current project first."
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {"ok": False, "triggered": False, "path": str(p), "error": f"{type(exc).__name__}: {exc}"}
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or f"open exited with status {proc.returncode}").strip()
            return {"ok": False, "triggered": False, "path": str(p), "error": err,
                    "hint": f"Reopen {p.name} via FL Studio's File > Recent files menu."}
    elif sys.platform == "win32":
        if fl_render.fl_instance_count() > 0:
            return {
                "ok": False,
                "triggered": False,
                "path": str(p),
                "error": "fl_already_running_windows",
                "hint": (
                    "FL Studio on Windows opens a duplicate instance when launched via CLI, which "
                    "would break the MIDI bridge and process loopback. Reopen the project via "
                    "File > Recent files inside your running FL Studio window."
                ),
            }
        exe = fl_render.executable()
        if exe is None:
            return {"ok": False, "triggered": False, "path": str(p),
                    "error": "FL Studio's executable (FL64.exe) was not found",
                    "hint": "Set FLMCP_FL_BINARY to FL64.exe, or open the project from FL's File menu."}
        cmd = [str(exe), str(p)]
        note = "Launched FL64.exe with the project file."
        flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        try:
            subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, creationflags=flags)
        except OSError as exc:
            return {"ok": False, "triggered": False, "path": str(p), "error": f"{type(exc).__name__}: {exc}"}
    else:
        return {"ok": False, "triggered": False, "path": str(p),
                "error": f"Reopening projects isn't supported on {sys.platform}"}
    out: dict[str, Any] = {"ok": True, "triggered": True, "reload_requested": True, "path": str(p),
                           "note": note, "load_confirmed": None}
    if wait > 0:
        deadline = time.monotonic() + wait
        title = None
        target_name = p.name.casefold()
        while True:
            title = fl_main_window_title()
            parsed = flp_transaction.parse_fl_window_title(title) if title else None
            if parsed and parsed.casefold() == target_name:
                break
            if time.monotonic() >= deadline:
                break
            time.sleep(0.25)
        out["window_title"] = title
        parsed = flp_transaction.parse_fl_window_title(title) if title else None
        out["loaded"] = bool(parsed and parsed.casefold() == target_name)
    if confirm > 0:
        out["load_confirmed"] = _confirm_project_load(requested_at, confirm)
    return out
