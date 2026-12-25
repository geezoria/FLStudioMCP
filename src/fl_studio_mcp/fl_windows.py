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
import math
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path, PureWindowsPath
from typing import Any

log = logging.getLogger("fl_studio_mcp.fl_windows")

MAIN_FORM_CLASS = "TFruityLoopsMainForm"
WELCOME_WIZARD_CLASS = "TWelcomeWizard"
DIALOG_CLASS = "TMsgForm"
# FL's own message boxes; the second one carries its trial and licence notices.
MESSAGE_CLASSES = (DIALOG_CLASS, "TFLMsgForm")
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
# Child window classes that indicate a file picker, list, or text-entry dialog
# rather than FL's 5-button Recording prompt (Win32 + Delphi VCL).
_DISALLOWED_PROMPT_CHILD_CLASSES = frozenset({
    "duiviewwndclassname",
    "shelldll_defview",
    "syslistview32",
    "systreeview32",
    "edit",
    "richedit20w",
    "richedit20a",
    "combobox",
    "comboboxex32",
    "listbox",
    "tedit",
    "tmemo",
    "tlistbox",
    "tlistview",
    "ttreeview",
    "tcombobox",
    "trichedit",
    "tquickedit",
})
_NON_RECORD_PROMPT_TITLES = frozenset({
    "confirm",
    "warning",
    "error",
    "fl studio",
    "save",
    "open",
    "information",
})
WM_LBUTTONDOWN = 0x0201
WM_LBUTTONUP = 0x0202
MK_LBUTTON = 0x0001
MAC_FL_BUNDLE_ID = "com.image-line.flstudio"
MAC_ACCESSIBILITY_SETTINGS_URL = (
    "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility"
)
_MAC_MODAL_TITLES = ("Recording", "Confirm", "Warning", "Error", "Save changes")
_MAC_FL_OWNER_NAMES = ("OsxFL", "FL Studio", "FL Studio 2026", "FL Studio 2025", "FL Studio 2024")
_MAC_WELCOME_TITLES = ("Welcome to FL Studio",)


def _mac_cf_string_to_py(cf: Any, cf_str: Any) -> str | None:
    if not cf_str:
        return None
    import ctypes

    k_utf8 = 0x08000100
    buf = ctypes.create_string_buffer(1024)
    if cf.CFStringGetCString(cf_str, buf, len(buf), k_utf8):
        return buf.value.decode("utf-8", errors="replace")
    return None


def _mac_screen_locked() -> bool:
    """Return True when macOS reports `CGSSessionScreenIsLocked` on the active GUI session."""
    if sys.platform != "darwin":
        return False
    try:
        import ctypes

        cg = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
        cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
        cg.CGSessionCopyCurrentDictionary.argtypes = []
        cg.CGSessionCopyCurrentDictionary.restype = ctypes.c_void_p
        cf.CFStringCreateWithCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
        cf.CFStringCreateWithCString.restype = ctypes.c_void_p
        cf.CFDictionaryGetValue.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        cf.CFDictionaryGetValue.restype = ctypes.c_void_p
        cf.CFBooleanGetValue.argtypes = [ctypes.c_void_p]
        cf.CFBooleanGetValue.restype = ctypes.c_bool
        cf.CFRelease.argtypes = [ctypes.c_void_p]
        cf.CFRelease.restype = None

        session = cg.CGSessionCopyCurrentDictionary()
        if not session:
            return False
        key = cf.CFStringCreateWithCString(None, b"CGSSessionScreenIsLocked", 0x08000100)
        try:
            if not key:
                return False
            val = cf.CFDictionaryGetValue(session, key)
            return bool(val and cf.CFBooleanGetValue(val))
        finally:
            if key:
                cf.CFRelease(key)
            cf.CFRelease(session)
    except Exception:  # noqa: BLE001
        return False


def _mac_cg_fl_windows() -> list[dict[str, Any]]:
    """Inspect on-screen FL Studio windows via CoreGraphics (`CGWindowListCopyWindowInfo`).

    FL Studio's macOS GUI toolkit (`MacVclCocoa_x64`) exposes 0 `AXWindow` elements to
    System Events, so CoreGraphics window metadata is used alongside Accessibility to
    detect FL's main window, modal `Confirm`/`Recording` dialogs, and startup modals.
    """
    if sys.platform != "darwin":
        return []
    try:
        import ctypes

        cg = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
        cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")

        k_utf8 = 0x08000100
        k_on_screen = 1 << 0  # kCGWindowListOptionOnScreenOnly
        k_exclude_desktop = 1 << 4  # kCGWindowListExcludeDesktopElements
        k_int64 = 4  # kCFNumberSInt64Type
        k_double = 6  # kCFNumberFloat64Type

        cg.CGWindowListCopyWindowInfo.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
        cg.CGWindowListCopyWindowInfo.restype = ctypes.c_void_p
        cf.CFArrayGetCount.argtypes = [ctypes.c_void_p]
        cf.CFArrayGetCount.restype = ctypes.c_long
        cf.CFArrayGetValueAtIndex.argtypes = [ctypes.c_void_p, ctypes.c_long]
        cf.CFArrayGetValueAtIndex.restype = ctypes.c_void_p
        cf.CFDictionaryGetValue.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        cf.CFDictionaryGetValue.restype = ctypes.c_void_p
        cf.CFStringCreateWithCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
        cf.CFStringCreateWithCString.restype = ctypes.c_void_p
        cf.CFStringGetCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32]
        cf.CFStringGetCString.restype = ctypes.c_bool
        cf.CFNumberGetValue.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.c_void_p]
        cf.CFNumberGetValue.restype = ctypes.c_bool
        cf.CFRelease.argtypes = [ctypes.c_void_p]
        cf.CFRelease.restype = None

        win_list = cg.CGWindowListCopyWindowInfo(k_on_screen | k_exclude_desktop, 0)
        if not win_list:
            return []

        key_names = (
            b"kCGWindowOwnerName",
            b"kCGWindowName",
            b"kCGWindowOwnerPID",
            b"kCGWindowLayer",
            b"kCGWindowBounds",
            b"Width",
            b"Height",
        )
        keys = {name: cf.CFStringCreateWithCString(None, name, k_utf8) for name in key_names}
        try:
            def _cf_int(num_ref: Any) -> int:
                if not num_ref:
                    return 0
                out = ctypes.c_int64()
                return int(out.value) if cf.CFNumberGetValue(num_ref, k_int64, ctypes.byref(out)) else 0

            def _cf_float(num_ref: Any) -> float:
                if not num_ref:
                    return 0.0
                out = ctypes.c_double()
                return float(out.value) if cf.CFNumberGetValue(num_ref, k_double, ctypes.byref(out)) else 0.0

            results: list[dict[str, Any]] = []
            count = cf.CFArrayGetCount(win_list)
            for idx in range(count):
                item = cf.CFArrayGetValueAtIndex(win_list, idx)
                if not item:
                    continue
                owner = _mac_cf_string_to_py(cf, cf.CFDictionaryGetValue(item, keys[b"kCGWindowOwnerName"])) or ""
                owner_cf = owner.casefold()
                if not (owner_cf == "osxfl" or owner_cf.startswith("fl studio")):
                    continue
                name = _mac_cf_string_to_py(cf, cf.CFDictionaryGetValue(item, keys[b"kCGWindowName"])) or ""
                pid = _cf_int(cf.CFDictionaryGetValue(item, keys[b"kCGWindowOwnerPID"]))
                layer = _cf_int(cf.CFDictionaryGetValue(item, keys[b"kCGWindowLayer"]))
                bounds = cf.CFDictionaryGetValue(item, keys[b"kCGWindowBounds"])
                width = _cf_float(cf.CFDictionaryGetValue(bounds, keys[b"Width"])) if bounds else 0.0
                height = _cf_float(cf.CFDictionaryGetValue(bounds, keys[b"Height"])) if bounds else 0.0
                results.append({
                    "pid": pid,
                    "owner": owner,
                    "name": name,
                    "layer": layer,
                    "width": width,
                    "height": height,
                })
            return results
        finally:
            for k in keys.values():
                if k:
                    cf.CFRelease(k)
            cf.CFRelease(win_list)
    except Exception:  # noqa: BLE001
        log.debug("CoreGraphics window enumeration failed on macOS", exc_info=True)
        return []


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
    dialogs: list[str] = []
    if macos_accessibility_trusted():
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
            if res.returncode == 0:
                dialogs.extend(line.strip() for line in res.stdout.splitlines() if line.strip())
        except (OSError, subprocess.TimeoutExpired):
            pass

    modal_lower = {t.casefold() for t in _MAC_MODAL_TITLES}
    seen = {d.casefold() for d in dialogs}
    for win in _mac_cg_fl_windows():
        name = str(win.get("name") or "").strip()
        if name and name.casefold() in modal_lower and name.casefold() not in seen:
            dialogs.append(name)
            seen.add(name.casefold())
    return dialogs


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

    win_dll = getattr(ctypes, "WinDLL", None)
    if win_dll is None:
        return None
    u = win_dll("user32", use_last_error=True)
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
    get_dpi = getattr(u, "GetDpiForWindow", None)
    if get_dpi is not None:
        get_dpi.argtypes = [wintypes.HWND]
        get_dpi.restype = wintypes.UINT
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
            if cls in MESSAGE_CLASSES and pid in fl_pids]


def close_message_boxes(pid: int) -> list[str]:
    """Close the message boxes process `pid` is showing and return their titles.

    Meant for a command-line FL, where nobody is there to answer. Closing a box
    is the same as pressing Esc on it.
    """
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return []
    user32 = _user32()
    if user32 is None:
        return []
    closed: list[str] = []
    try:
        for hwnd, cls, title, owner in _windows(user32):
            if owner == pid and cls in MESSAGE_CLASSES:
                user32.PostMessageW(hwnd, WM_CLOSE, 0, 0)
                closed.append(title.strip() or cls)
    except Exception:
        log.debug("could not close the message boxes of process %s", pid, exc_info=True)
    return closed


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


def _record_prompt_fallback_buttons(
    user32,
    hwnd: int,
    title: str = "",
) -> list[tuple[int, int]] | None:
    """Structural check for a localized FL Recording prompt on Windows.

    Rejects known non-Recording dialog titles, requires zero file-dialog/list/edit
    child controls, and requires exactly `len(RECORD_PROMPT_CHOICES)` visible,
    untitled (`title == ""`) child `BUTTON_CLASS` controls stacked in a single
    non-overlapping vertical column (`rect_i.bottom <= rect_{i+1}.top` with
    consistent `left` and `width`).
    """
    if title.strip().casefold() in _NON_RECORD_PROMPT_TITLES:
        return None
    children = _windows(user32, hwnd)
    if any(cls.casefold() in _DISALLOWED_PROMPT_CHILD_CLASSES for _, cls, _, _ in children):
        return None
    visible_buttons = [
        (child, btn_title)
        for child, cls, btn_title, _ in children
        if cls == BUTTON_CLASS and user32.IsWindowVisible(child)
    ]
    if len(visible_buttons) != len(RECORD_PROMPT_CHOICES):
        return None
    if any(btn_title != "" for _, btn_title in visible_buttons):
        return None
    rects: list[tuple[int, int, int, int, int]] = []
    for child, _ in visible_buttons:
        bounds = _rect(user32, child)
        if bounds is None:
            return None
        left, top, right, bottom = bounds
        if right <= left or bottom <= top:
            return None
        rects.append((top, left, right, bottom, child))
    rects.sort(key=lambda item: item[0])
    if not all(rects[i][3] <= rects[i + 1][0] for i in range(len(rects) - 1)):
        return None
    lefts = [r[1] for r in rects]
    widths = [r[2] - r[1] for r in rects]
    if max(lefts) - min(lefts) > 16 or max(widths) - min(widths) > 24:
        return None
    return [(top, child) for top, _left, _right, _bottom, child in rects]


def answer_record_prompt(choice: int = NOTES_AND_AUTOMATION, wait: float = 1.0) -> str | None:
    """Answer FL's "What would you like to record?" prompt if it appears within `wait` s.

    Matches the English dialog title (`RECORD_PROMPT_TITLE`) first; when no dialog
    matches that title, falls back to a unique visible FL `DIALOG_CLASS` window
    belonging to FL's PID that holds exactly `len(RECORD_PROMPT_CHOICES)` vertically
    stacked `BUTTON_CLASS` controls and no file-dialog/list/edit child controls.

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
            dialogs = _fl_dialogs(user32)
            for hwnd, title in dialogs:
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

            # Localized UI fallback: only when no dialog matched the English title.
            fallback_matches: list[tuple[int, str, list[tuple[int, int]]]] = []
            for hwnd, title in dialogs:
                buttons = _record_prompt_fallback_buttons(user32, hwnd, title=title)
                if buttons is not None:
                    fallback_matches.append((hwnd, title, buttons))
            if len(fallback_matches) == 1:
                _hwnd, matched_title, buttons = fallback_matches[0]
                log.debug("Matched localized FL record prompt %r via 5-button vertical fallback",
                          matched_title)
                _click(user32, buttons[choice][1])
                return RECORD_PROMPT_CHOICES[choice]
            if len(fallback_matches) > 1:
                log.warning("Multiple FL dialogs (%d) matched localized record-prompt heuristic; not answering",
                            len(fallback_matches))
                return None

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


def _process_image_path(pid: int) -> Path | None:
    """Return the full executable path of Windows process `pid` via QueryFullProcessImageNameW."""
    if sys.platform != "win32" or isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return None
    import ctypes
    from ctypes import wintypes

    win_dll = getattr(ctypes, "WinDLL", None)
    if win_dll is None:
        return None
    try:
        kernel32 = win_dll("kernel32", use_last_error=True)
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
            raw = buf.value.strip()
            return Path(raw) if raw else None
        finally:
            kernel32.CloseHandle(handle)
    except Exception:
        log.debug("could not query executable path for pid %s", pid, exc_info=True)
        return None


def _process_dir(pid: int):
    img = _process_image_path(pid)
    return img.parent if img is not None else None


def _rect(user32, hwnd: int) -> tuple[int, int, int, int] | None:
    import ctypes
    from ctypes import wintypes

    rect = wintypes.RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        return None
    return rect.left, rect.top, rect.right, rect.bottom


def scaled_tools_icon_point(
    caption_width: int,
    caption_height: int,
    dpi: int | float | None = None,
) -> tuple[int, int]:
    """Return DPI- and scaling-aware `(x, y)` click coordinates for the Piano Roll Tools wrench.

    Scales `TOOLS_ICON` from `caption_height / CAPTION_HEIGHT` when `caption_height > 0`,
    falling back to `dpi / 96.0` when `caption_height <= 0` (or `1.0` when DPI is unavailable,
    non-positive, or non-finite), and clamps coordinates cleanly inside
    `(1..caption_width-1, 1..caption_height-1)`.
    """
    w = (
        int(caption_width)
        if not isinstance(caption_width, bool)
        and isinstance(caption_width, (int, float))
        and math.isfinite(caption_width)
        else 0
    )
    h = (
        int(caption_height)
        if not isinstance(caption_height, bool)
        and isinstance(caption_height, (int, float))
        and math.isfinite(caption_height)
        else 0
    )

    valid_dpi: float | None = None
    if (
        dpi is not None
        and not isinstance(dpi, bool)
        and isinstance(dpi, (int, float))
        and math.isfinite(dpi)
        and dpi > 0
    ):
        valid_dpi = float(dpi)

    if h > 0:
        scale = h / CAPTION_HEIGHT
    elif valid_dpi is not None:
        scale = valid_dpi / 96.0
    else:
        scale = 1.0

    scale = max(0.25, min(16.0, scale))

    x = round(TOOLS_ICON[0] * scale)
    y = round(TOOLS_ICON[1] * scale)

    if w >= 2:
        x = max(1, min(w - 1, x))
    elif w == 1:
        x = 0
    else:
        x = max(1, x)

    if h >= 2:
        y = max(1, min(h - 1, y))
    elif h == 1:
        y = 0
    else:
        y = max(1, y)

    return int(x), int(y)


def _window_dpi(user32, hwnd: int) -> int | None:
    """Query Win32 `GetDpiForWindow(hwnd)` when supported, else None."""
    get_dpi = getattr(user32, "GetDpiForWindow", None)
    if get_dpi is None:
        return None
    try:
        dpi = int(get_dpi(hwnd))
        return dpi if dpi > 0 else None
    except Exception:
        return None


def _tools_icon_coords(user32, caption_hwnd: int) -> tuple[int, int]:
    """Compute scaled Tools-icon coordinates for a Piano Roll caption HWND."""
    bounds = _rect(user32, caption_hwnd)
    dpi = _window_dpi(user32, caption_hwnd)
    if bounds is None:
        return scaled_tools_icon_point(0, 0, dpi=dpi)
    left, top, right, bottom = bounds
    return scaled_tools_icon_point(right - left, bottom - top, dpi=dpi)


def _find_piano_roll_caption(user32, form: int) -> tuple[int, tuple[int, int, int, int]] | None:
    """Return `(caption_hwnd, (left, top, right, bottom))` for the topmost visible positive-sized caption."""
    candidates: list[tuple[int, int, tuple[int, int, int, int]]] = []
    for hwnd, cls, _, _ in _windows(user32, form):
        if cls != CAPTION_CLASS or int(user32.GetParent(hwnd) or 0) != int(form):
            continue
        if not user32.IsWindowVisible(hwnd):
            continue
        bounds = _rect(user32, hwnd)
        if bounds is None:
            continue
        left, top, right, bottom = bounds
        if right <= left or bottom <= top:
            continue
        candidates.append((top, hwnd, bounds))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    _, caption_hwnd, caption_bounds = candidates[0]
    return caption_hwnd, caption_bounds


def _post_keys(user32, hwnd: int, keys) -> None:
    for vk in keys:
        user32.PostMessageW(hwnd, WM_KEYDOWN, vk, 0x00000001)
        user32.PostMessageW(hwnd, WM_KEYUP, vk, 0xC0000001)


def _popup_menus(user32, pids) -> set[int]:
    return {hwnd for hwnd, cls, _, pid in _windows(user32)
            if cls == POPUP_MENU_CLASS and pid in pids}


def _find_piano_roll(user32, mains, pids=None) -> int | None:
    main_hwnds = [int(m[0]) if isinstance(m, tuple) else int(m) for m in mains]
    for main in main_hwnds:
        for hwnd, cls, title, _ in _windows(user32, main):
            if (cls == PIANO_ROLL_FORM_CLASS and title.startswith(PIANO_ROLL_TITLE)
                    and user32.IsWindowVisible(hwnd)):
                return hwnd
    # Detached Piano Roll windows (e.g. on a second monitor) are top-level
    # TEventEditForm windows owned by FL's PID rather than children of the main form.
    top_windows = _windows(user32)
    if pids is None:
        main_set = set(main_hwnds)
        fl_pids = {pid for hwnd, cls, _, pid in top_windows
                   if hwnd in main_set or (not main_set and cls == MAIN_FORM_CLASS)}
    else:
        fl_pids = set(pids)
    if not fl_pids:
        return None
    for hwnd, cls, title, pid in top_windows:
        if (cls == PIANO_ROLL_FORM_CLASS and pid in fl_pids
                and title.startswith(PIANO_ROLL_TITLE)
                and user32.IsWindowVisible(hwnd)):
            return hwnd
    return None


def mac_repeat_fallback_allowed(last_script_verified: bool = False) -> bool:
    """May macOS press Cmd+Opt+Y ("repeat last script") when the named menu item is unavailable?

    That shortcut runs whatever Piano Roll script FL ran last, so it is off by default.
    It is allowed when the user opts in with ``FLMCP_MAC_REPEAT_FALLBACK=1`` or when the
    caller knows ComposeWithLLM itself was the last script run (``last_script_verified``).
    """
    raw = (os.environ.get("FLMCP_MAC_REPEAT_FALLBACK") or "").strip().lower()
    return raw in {"1", "true", "yes", "on"} or bool(last_script_verified)


def _mac_piano_roll_script(
    script_name: str = "ComposeWithLLM",
    *,
    timeout: float = 8.0,
    allow_hotkey_fallback: bool = True,
) -> dict:
    """Trigger a Piano Roll script on macOS.

    When Accessibility (AX) permission is granted, first attempts a bounded,
    batch-filtered named menu lookup (Tools -> Scripts -> ``<script_stem>``)
    through System Events. Falls back to ``Cmd+Opt+Y`` (repeat last script)
    within the time/node budget when FL's AX hierarchy does not expose the named
    menu item (unless ``allow_hotkey_fallback=False``).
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
    fallback_block = (
        '        tell fl to keystroke "y" using {command down, option down}\n'
        '        return "hotkey"'
        if allow_hotkey_fallback
        else '        return "menu_not_found"'
    )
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
{fallback_block}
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
    if not allow_hotkey_fallback or stdout == "menu_not_found":
        return {
            "ok": False,
            "reason": (
                f"Named Piano Roll menu item {clean_stem!r} was not exposed by macOS Accessibility "
                "(Cmd+Opt+Y fallback disabled)."
            ),
            "method": "manual_required",
            "deterministic": False,
            "script_name": clean_stem,
            "ax_checked": ax_trusted,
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


def run_piano_roll_script(
    script: str,
    user_folder,
    wait: float = 1.5,
    *,
    allow_hotkey_fallback: bool = True,
) -> dict:
    """Run a piano-roll script from the open piano roll's Tools menu.

    Returns {"ok": True, "steps": n} once Enter was posted on the script's menu
    item, or {"ok": False, "reason": ...}. It doesn't wait for the script to run.
    """
    if sys.platform == "darwin":
        return _mac_piano_roll_script(
            script,
            timeout=max(2.0, float(wait)),
            allow_hotkey_fallback=allow_hotkey_fallback,
        )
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
        form = _find_piano_roll(user32, [hwnd for hwnd, _ in mains], pids=pids)
        while form is None and time.monotonic() < deadline:
            time.sleep(0.05)
            form = _find_piano_roll(user32, [hwnd for hwnd, _ in mains], pids=pids)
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

        caption_info = _find_piano_roll_caption(user32, form)
        if caption_info is None:
            return {"ok": False, "reason": "the piano roll's caption bar was not found"}
        caption, _caption_bounds = caption_info
        x, y = _tools_icon_coords(user32, caption)
        lparam = ((y & 0xFFFF) << 16) | (x & 0xFFFF)

        stale_menus = _popup_menus(user32, pids)
        if stale_menus:
            for menu in stale_menus:  # a menu left open would take the keys
                _post_keys(user32, menu, [VK_ESCAPE])
            dismiss_deadline = time.monotonic() + 0.15
            while _popup_menus(user32, pids) & stale_menus and time.monotonic() < dismiss_deadline:
                time.sleep(0.01)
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


def _mac_piano_roll_diagnostics() -> dict[str, Any]:
    """Read-only macOS diagnostics for automated Piano Roll script triggering."""
    ax_trusted = macos_accessibility_trusted()
    dialogs = open_dialogs()
    fl_window_found = False
    piano_roll_visible = False
    fl_frontmost = False
    frontmost_app: str | None = None
    frontmost_bundle: str | None = None

    if ax_trusted:
        script = f"""
tell application "System Events"
    set frontApp to ""
    set frontBundle to ""
    try
        set fp to first application process whose frontmost is true
        set frontApp to name of fp as text
        try
            set rawB to bundle identifier of fp
            if rawB is not missing value then set frontBundle to rawB as text
        end try
    end try
    set flFound to "0"
    set prVisible to "0"
    set flFront to "0"
    set matches to (application processes whose bundle identifier is "{MAC_FL_BUNDLE_ID}")
    if (count of matches) > 0 then
        set fl to item 1 of matches
        if frontmost of fl then set flFront to "1"
        try
            if (count of windows of fl) > 0 then set flFound to "1"
            repeat with w in (windows of fl)
                try
                    set rawN to name of w
                    if rawN is not missing value and (rawN as text) contains "{PIANO_ROLL_TITLE}" then
                        set prVisible to "1"
                        exit repeat
                    end if
                end try
            end repeat
        end try
    end if
    return flFound & linefeed & prVisible & linefeed & flFront & linefeed & frontApp & linefeed & frontBundle
end tell
"""
        try:
            res = subprocess.run(
                ["/usr/bin/osascript", "-e", script],
                capture_output=True,
                text=True,
                timeout=1.5,
            )
            if res.returncode == 0:
                lines = res.stdout.splitlines()
                fl_window_found = len(lines) > 0 and lines[0].strip() == "1"
                piano_roll_visible = len(lines) > 1 and lines[1].strip() == "1"
                fl_frontmost = len(lines) > 2 and lines[2].strip() == "1"
                frontmost_app = lines[3].strip() or None if len(lines) > 3 else None
                frontmost_bundle = lines[4].strip() or None if len(lines) > 4 else None
        except (OSError, subprocess.TimeoutExpired):
            log.debug("macOS piano roll diagnostics osascript failed", exc_info=True)

    cg_wins = _mac_cg_fl_windows()
    if cg_wins:
        fl_window_found = True
        if not piano_roll_visible:
            pr_cf = PIANO_ROLL_TITLE.casefold()
            if any(pr_cf in str(w.get("name") or "").casefold() for w in cg_wins):
                piano_roll_visible = True
    screen_locked = _mac_screen_locked()

    out: dict[str, Any] = {
        "platform": "darwin",
        "fl_window_found": fl_window_found,
        "piano_roll_visible": piano_roll_visible,
        "accessibility_trusted": ax_trusted,
        "frontmost_app": frontmost_app,
        "frontmost_bundle": frontmost_bundle,
        "fl_frontmost": fl_frontmost,
        "screen_locked": screen_locked,
        "open_dialogs": dialogs,
        "can_trigger": bool(
            ax_trusted and fl_window_found and fl_frontmost and piano_roll_visible and not dialogs and not screen_locked
        ),
    }
    if not ax_trusted:
        out["hint"] = (
            "Allow Accessibility for the calling app in System Settings > Privacy & Security "
            f"({MAC_ACCESSIBILITY_SETTINGS_URL})."
        )
    elif screen_locked:
        out["hint"] = (
            "macOS display session is locked; unlock the screen so FL Studio can become frontmost "
            "for automated Piano Roll shortcuts."
        )
    return out


def piano_roll_trigger_diagnostics() -> dict[str, Any]:
    """Structured read-only diagnostics for automated Piano Roll script triggering.

    Reports platform, whether FL Studio's main window is found, whether a Piano Roll
    window is visible, caption height & DPI (Windows) or Accessibility trust &
    frontmost app (macOS), and any currently open modal dialogs. Never raises.
    """
    if sys.platform == "darwin":
        return _mac_piano_roll_diagnostics()
    if sys.platform != "win32":
        return {
            "platform": sys.platform,
            "fl_window_found": False,
            "piano_roll_visible": False,
            "open_dialogs": [],
            "can_trigger": False,
            "reason": f"automatic triggering unavailable on {sys.platform}",
        }
    user32 = _user32()
    if user32 is None:
        return {
            "platform": "win32",
            "fl_window_found": False,
            "piano_roll_visible": False,
            "caption_found": False,
            "caption_width": None,
            "caption_height": None,
            "dpi": None,
            "tools_icon_point": None,
            "open_dialogs": [],
            "can_trigger": False,
            "reason": "user32 unavailable",
        }
    try:
        windows = _windows(user32)
        mains = [(hwnd, pid) for hwnd, cls, _, pid in windows if cls == MAIN_FORM_CLASS]
        fl_window_found = bool(mains)
        dialogs = open_dialogs()
        pids = {pid for _, pid in mains}
        form = _find_piano_roll(user32, [hwnd for hwnd, _ in mains], pids=pids) if mains else None
        piano_roll_visible = form is not None
        caption_found = False
        caption_width: int | None = None
        caption_height: int | None = None
        dpi: int | None = None
        tools_icon_point: list[int] | None = None

        if form is not None:
            caption_info = _find_piano_roll_caption(user32, form)
            if caption_info is not None:
                caption_hwnd, (left, top, right, bottom) = caption_info
                caption_found = True
                caption_width = right - left
                caption_height = bottom - top
                dpi = _window_dpi(user32, caption_hwnd)
                px, py = scaled_tools_icon_point(caption_width, caption_height, dpi=dpi)
                tools_icon_point = [px, py]
            else:
                dpi = _window_dpi(user32, form)
        elif mains:
            dpi = _window_dpi(user32, mains[0][0])

        return {
            "platform": "win32",
            "fl_window_found": fl_window_found,
            "piano_roll_visible": piano_roll_visible,
            "caption_found": caption_found,
            "caption_width": caption_width,
            "caption_height": caption_height,
            "dpi": dpi,
            "tools_icon_point": tools_icon_point,
            "open_dialogs": dialogs,
            "can_trigger": bool(
                fl_window_found
                and piano_roll_visible
                and caption_found
                and caption_width is not None
                and caption_width > 0
                and caption_height is not None
                and caption_height > 0
                and not dialogs
            ),
        }
    except Exception as exc:
        log.debug("piano_roll_trigger_diagnostics failed", exc_info=True)
        return {
            "platform": "win32",
            "fl_window_found": False,
            "piano_roll_visible": False,
            "caption_found": False,
            "caption_width": None,
            "caption_height": None,
            "dpi": None,
            "tools_icon_point": None,
            "open_dialogs": [],
            "can_trigger": False,
            "error": f"{type(exc).__name__}: {exc}",
        }


# --- Main window, Save-as dialog and reopening a project -----------------------


def _mac_main_window_title() -> str | None:
    if macos_accessibility_trusted():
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
            if res.returncode == 0:
                title = res.stdout.strip()
                if title:
                    return title
        except (OSError, subprocess.TimeoutExpired):
            pass

    modal_lower = {t.casefold() for t in _MAC_MODAL_TITLES}
    candidates = [
        w for w in _mac_cg_fl_windows()
        if int(w.get("layer", 0)) == 0
        and str(w.get("name") or "").strip()
        and str(w.get("name") or "").strip().casefold() not in modal_lower
    ]
    if not candidates:
        return None
    # Prefer the largest non-modal on-screen FL Studio window (main workspace frame).
    best = max(candidates, key=lambda w: float(w.get("width") or 0.0) * float(w.get("height") or 0.0))
    return str(best["name"]).strip() or None


def fl_main_window_title() -> str | None:
    """Caption of FL Studio's main window (it names the open project), or None.

    Windows reads the `TFruityLoopsMainForm` window; macOS tries System Events
    and falls back to CoreGraphics window metadata; other platforms return None."""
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


def fl_welcome_wizard_open(*, bridge_offline: bool = False) -> bool:
    """True when FL Studio's modal startup Welcome dialog is open (Windows or macOS).

    On macOS FL 2026 (`OsxFL`), the startup modal (`~858x563`, untitled) sits at
    z-order index 0 in front of the `FL Studio 2026` main frame while blocking
    MIDI controller init. Pass `bridge_offline=True` (as `flmcp doctor` does when
    no heartbeat exists yet) to detect that modal without false-positiving on
    normal untitled child windows once the bridge is running.
    """
    if sys.platform == "darwin":
        wins = _mac_cg_fl_windows()
        if not wins:
            return False
        layer0 = [w for w in wins if int(w.get("layer", 0)) == 0 and float(w.get("width") or 0.0) > 100]
        if not layer0:
            return False
        for w in layer0:
            name = str(w.get("name") or "").strip().casefold()
            if any(t.casefold() in name for t in _MAC_WELCOME_TITLES):
                return True
        front = layer0[0]
        front_untitled = not str(front.get("name") or "").strip()
        front_modal_sized = float(front.get("width") or 0.0) < 1100.0 and float(front.get("height") or 0.0) < 750.0
        if front_untitled and front_modal_sized and (len(layer0) == 1 or bridge_offline):
            return True
        return False
    if sys.platform != "win32":
        return False
    user32 = _user32()
    if user32 is None:
        return False
    try:
        wins = _windows(user32)
        fl_pids = {pid for _hwnd, cls, _title, pid in wins if cls == MAIN_FORM_CLASS}
        if not fl_pids:
            return False
        return any(cls == WELCOME_WIZARD_CLASS and pid in fl_pids for _hwnd, cls, _title, pid in wins)
    except Exception:
        log.debug("could not inspect FL Welcome wizard state", exc_info=True)
        return False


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


def _norm_path_key(path: Path) -> str:
    raw = os.path.normpath(str(path)).replace("\\", "/")
    return raw.casefold() if sys.platform in ("win32", "darwin") else raw


def reload_project_guidance(flp_path: str | Path) -> dict[str, Any]:
    """Summarize how to reload `flp_path` in FL Studio on the current platform.

    Reports whether `reopen_project_in_fl` can do it (macOS, or Windows with at most
    one FL running) or the user must use `File > Recent files`, along with the exact
    project filename and FL's MRU status.
    """
    from . import fl_render, flp_transaction

    p = Path(flp_path).expanduser()
    try:
        resolved = p.resolve()
    except OSError:
        resolved = p
    filename = p.name
    exists = resolved.is_file()

    try:
        instances = int(fl_render.fl_instance_count())
    except Exception:
        instances = 0
    fl_running = instances > 0

    try:
        recent = flp_transaction.recent_flp_paths()
    except Exception:
        recent = []

    target_keys = {_norm_path_key(p), _norm_path_key(resolved)}
    mru_index: int | None = None
    mru_filename_match = False
    for idx, entry in enumerate(recent):
        entry_keys = {_norm_path_key(entry)}
        try:
            entry_keys.add(_norm_path_key(entry.resolve()))
        except OSError:
            log.debug("could not resolve MRU entry %s", entry, exc_info=True)
        if target_keys & entry_keys:
            mru_index = idx
            mru_filename_match = True
            break
        if entry.name.casefold() == filename.casefold():
            mru_filename_match = True

    in_mru = mru_index is not None
    open_title = fl_main_window_title() if fl_running else None
    open_name = flp_transaction.parse_fl_window_title(open_title) if open_title else None
    currently_open = bool(open_name and open_name.casefold() == filename.casefold())

    if sys.platform == "darwin":
        can_trigger_directly = True
        requires_manual_recent_files = False
        method = "open_apple_event"
        guidance = (
            f"Live reload can be triggered directly on macOS via reopen_project_in_fl() "
            f"for '{filename}'."
        )
    elif sys.platform == "win32":
        if fl_running:
            if mru_index is not None:
                manual_method = "manual_recent_files"
                manual_step = f"File > Recent files (item #{mru_index + 1} in FL's MRU list)"
            else:
                manual_method = "manual_file_open"
                manual_step = f"File > Open (Ctrl+O): '{resolved}'"
            can_trigger_directly = instances == 1
            requires_manual_recent_files = not can_trigger_directly
            if can_trigger_directly:
                method = "hand_to_running_fl"
                guidance = (
                    f"reopen_project_in_fl() can open '{filename}' in the running FL Studio while FL has no "
                    f"unsaved changes. Otherwise reopen it via {manual_step}."
                )
            else:
                method = manual_method
                guidance = (
                    f"{instances} FL Studio processes are running, so '{filename}' could open in the wrong one. "
                    f"Close all but one, or reopen it via {manual_step}."
                )
        else:
            exe = fl_render.executable()
            can_trigger_directly = exe is not None
            requires_manual_recent_files = False
            method = "launch_fl64" if exe is not None else "manual_file_open"
            if exe is not None:
                guidance = (
                    f"FL Studio is closed on Windows; reopen_project_in_fl() can launch FL64.exe "
                    f"directly with '{filename}'."
                )
            else:
                guidance = (
                    f"FL Studio is closed, but FL64.exe was not found. Set FLMCP_FL_BINARY or open "
                    f"'{filename}' manually in FL Studio."
                )
    else:
        can_trigger_directly = False
        requires_manual_recent_files = False
        method = "unsupported"
        guidance = f"Automatic project reload is not supported on {sys.platform}. Open '{filename}' manually."

    return {
        "platform": sys.platform,
        "path": str(resolved),
        "filename": filename,
        "exists": exists,
        "fl_running": fl_running,
        "fl_running_instances": instances,
        "can_trigger_directly": can_trigger_directly,
        "requires_manual_recent_files": requires_manual_recent_files,
        "method": method,
        "mru": {
            "in_mru": in_mru,
            "index": mru_index,
            "position": mru_index + 1 if mru_index is not None else None,
            "is_most_recent": mru_index == 0,
            "recent_count": len(recent),
            "filename_match": mru_filename_match,
        },
        "currently_open": currently_open,
        "guidance": guidance,
    }


def _open_in_running_fl(path: Path, timeout: float) -> dict[str, Any]:
    from . import bridge_client, fl_handoff

    try:
        result = fl_handoff.open_project(
            path, bridge_client.get_client(), timeout=max(timeout, fl_handoff.LOAD_TIMEOUT_SEC))
    except fl_handoff.HandoffError as exc:
        out = exc.as_dict()
    except Exception as exc:  # noqa: BLE001 - the bridge didn't answer, so nothing was handed over
        out = {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "hint": f"The fLMCP bridge in FL Studio didn't answer, so '{path.name}' was not opened. "
                    "Run `flmcp doctor`, or reopen it via File > Recent files.",
        }
    else:
        return {**result, "triggered": True, "reload_requested": True, "path": str(path),
                "loaded": result["load_confirmed"] is True,
                "note": f"Handed {path.name} to the running FL Studio."}
    return {**out, "triggered": False, "path": str(path), "reload_guidance": reload_project_guidance(path)}


def reopen_project_in_fl(flp_path: str | Path, *, wait_load_sec: float = 0.0,
                         confirm_load_sec: float = 0.0) -> dict[str, Any]:
    """Ask FL Studio to open `flp_path`, in the FL that is already running if there is one.

    macOS sends an `odoc` Apple Event via `open -a` to the FL Studio app that is
    running (else the newest installed one), checking its exit status.
    On Windows a running FL takes the file through `fl_handoff.open_project`, which
    refuses while FL has unsaved changes and waits for the load itself; with FL closed
    this launches a detached `FL64.exe`. With `wait_load_sec` > 0, polls
    the main window title for an exact project filename match for up to 120 s.

    A successful answer only means the reopen was *requested* (`reload_requested`).
    With `confirm_load_sec` > 0 (max 120 s), polls the bridge's `project.loadStatus`
    for an `OnProjectLoad` newer than the request: `load_confirmed` is True (loaded),
    False (FL reported a load error) or None (no confirmation in time).
    Raises ValueError when the path isn't an existing .flp file or a wait is invalid."""
    p = Path(flp_path).expanduser()
    if p.suffix.lower() != ".flp":
        raise ValueError("flp_path must end with .flp")
    try:
        p = p.resolve()
    except OSError:
        log.debug("could not resolve flp_path %s before reopen", p, exc_info=True)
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
        if fl_render._check_fl_instance_count(fresh=True) > 0:
            return _open_in_running_fl(p, max(wait, confirm))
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


_FL_TITLE_SEGMENT_RE = re.compile(r"^FL Studio(?:\s+\d+(?:\.\d+)*)?$", re.IGNORECASE)
_DIRTY_TAG_RE = re.compile(r"(?:\s*[\(\[]\s*(?:unsaved|modified)\s*[\)\]])+\s*$", re.IGNORECASE)


def _fl_title_project_stem(title: str | None) -> str | None:
    """Extract the open project stem from FL's main window caption.

    Returns ``None`` when ``title`` is unavailable/blank, ``""`` when FL only
    displays its own product title (empty/new project), or the project stem
    without ``.flp`` or dirty markers.
    """
    if not isinstance(title, str):
        return None
    raw = title.strip()
    if not raw:
        return None
    parts = [part.strip() for part in raw.split(" - ") if part.strip()]
    kept: list[str] = []
    for part in parts:
        cleaned = _DIRTY_TAG_RE.sub("", part.rstrip("*").strip()).strip()
        if not cleaned or _FL_TITLE_SEGMENT_RE.match(cleaned):
            continue
        kept.append(cleaned)
    if not kept:
        return ""
    joined = _DIRTY_TAG_RE.sub("", " - ".join(kept).strip().rstrip("*").strip()).strip()
    if not joined:
        return ""
    basename = PureWindowsPath(joined).name if ("\\" in joined or "/" in joined) else joined
    if basename.casefold().endswith(".flp") and len(basename) > 4:
        return basename[:-4].strip()
    return basename.strip()


def _read_flp_song_title(flp_path: Path) -> str | None:
    try:
        from . import flp_parser

        return flp_parser.song_title(flp_path)
    except (OSError, ValueError):
        log.debug("could not read song title from %s", flp_path, exc_info=True)
        return None


def _fl_title_matches_project(
    title: str | None,
    flp_path: Path,
    *,
    song_title: str | None = None,
    read_song_title: bool = True,
) -> bool:
    """Return True when FL's window caption (or heartbeat project_title) names `flp_path`."""
    active_stem = _fl_title_project_stem(title)
    if not active_stem:
        return False
    if active_stem.casefold() == flp_path.stem.casefold():
        return True
    if ".flp" in str(title).casefold():
        return False
    song = song_title if song_title is not None else (_read_flp_song_title(flp_path) if read_song_title else None)
    return bool(song) and (_fl_title_project_stem(song) or "").casefold() == active_stem.casefold()


def _title_indicates_unsaved_changes(title: str | None) -> bool:
    """Return True when FL Studio's main window caption indicates unsaved edits."""
    if not title:
        return False
    stripped = title.strip()
    if stripped.endswith("*"):
        return True
    lower = stripped.casefold()
    if "(unsaved)" in lower or "[modified]" in lower:
        return True
    return any(part.strip().endswith("*") for part in stripped.split(" - "))


def _fl_blocking_dialogs(
    fl_pids: set[int] | None = None,
    *,
    user32: Any = None,
    windows: list[tuple[int, str, str, int]] | None = None,
) -> list[str]:
    """Titles of the visible message boxes and file dialogs owned by FL PIDs."""
    u32 = _user32() if user32 is None else user32
    if u32 is None and windows is None:
        return []
    try:
        win_list = windows if windows is not None else _windows(u32)
    except Exception:
        log.debug("could not enumerate blocking FL dialogs", exc_info=True)
        return []
    pids = fl_pids if fl_pids is not None else {
        pid for _, cls, _, pid in win_list if cls == MAIN_FORM_CLASS
    }
    if not pids:
        return []
    blocking_classes = (*MESSAGE_CLASSES, FILE_DIALOG_CLASS)
    found: list[str] = []
    for _hwnd, cls, title, pid in win_list:
        if pid in pids and cls in blocking_classes:
            found.append(title.strip() or cls)
    return found


def _default_changed_flag() -> Any:
    from .bridge_client import get_client

    return get_client().call("project.changedFlag")


def _query_fl_clean_state(changed_flag_fn: Callable[[], Any] | None = None) -> tuple[str, Any]:
    """Query FL's authoritative changed flag. Returns ``('clean' | 'dirty' | 'unknown', raw)``."""
    fn = _default_changed_flag if changed_flag_fn is None else changed_flag_fn
    try:
        raw = fn()
    except Exception as exc:
        log.debug("could not query FL project.changedFlag before relaunch: %s", exc)
        return "unknown", {"error": f"{type(exc).__name__}: {exc}"}
    if isinstance(raw, dict):
        if raw.get("ok") is False:
            return "unknown", raw
        flag = raw.get("flag")
        changed = raw.get("changed")
        if isinstance(flag, int) and not isinstance(flag, bool):
            if flag != 0 or changed is True:
                return "dirty", raw
            if changed in (False, None):
                return "clean", raw
            return "unknown", raw
        if isinstance(changed, bool):
            return ("dirty" if changed else "clean"), raw
        return "unknown", raw
    if isinstance(raw, bool):
        return ("dirty" if raw else "clean"), raw
    if isinstance(raw, int):
        return ("dirty" if raw != 0 else "clean"), raw
    return "unknown", raw


def _open_process_sync_handle(pid: int) -> tuple[Any, Any] | None:
    """Open a Windows SYNCHRONIZE handle for `pid`, or return None."""
    if sys.platform != "win32" or isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return None
    try:
        import ctypes
        from ctypes import wintypes

        win_dll = getattr(ctypes, "WinDLL", None)
        if win_dll is None:
            return None
        kernel32 = win_dll("kernel32", use_last_error=True)
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        handle = kernel32.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
        return (kernel32, handle) if handle else None
    except Exception:
        log.debug("could not open SYNCHRONIZE handle for pid %s", pid, exc_info=True)
        return None


def _close_win32_handle(sync_handle: tuple[Any, Any] | None) -> None:
    if sync_handle is None:
        return
    kernel32, handle = sync_handle
    try:
        from ctypes import wintypes

        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        kernel32.CloseHandle(handle)
    except Exception:
        log.debug("could not close process handle", exc_info=True)


def _wait_process_exit(pid: int, timeout_sec: float, *, sync_handle: tuple[Any, Any] | None = None) -> bool | None:
    """Wait up to `timeout_sec` for Windows `pid` to exit via WaitForSingleObject.

    Returns True (exited), False (timed out), or None (handle unavailable; fall back).
    """
    opened = sync_handle if sync_handle is not None else _open_process_sync_handle(pid)
    if opened is None:
        return None
    kernel32, handle = opened
    try:
        from ctypes import wintypes

        kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel32.WaitForSingleObject.restype = wintypes.DWORD
        timeout_ms = int(max(0.0, min(float(timeout_sec), 120.0)) * 1000)
        res = int(kernel32.WaitForSingleObject(handle, timeout_ms))
        if res == 0x00000000:  # WAIT_OBJECT_0
            return True
        if res == 0x00000102:  # WAIT_TIMEOUT
            return False
        return None
    except Exception:
        log.debug("WaitForSingleObject failed for pid %s", pid, exc_info=True)
        return None
    finally:
        if sync_handle is None:
            _close_win32_handle(opened)


def _confirm_relaunch_open(flp_path: Path, confirm_sec: float, launched_at: float) -> tuple[bool, str | None]:
    """Poll FL's window title (and fresh heartbeat telemetry) until `flp_path` is open."""
    deadline = time.monotonic() + max(0.0, confirm_sec)
    song_title = _read_flp_song_title(flp_path)
    last_title: str | None = None
    while True:
        title = fl_main_window_title()
        if title:
            last_title = title
            if _fl_title_matches_project(title, flp_path, song_title=song_title, read_song_title=False):
                return True, title
        try:
            from .bridge_client import BridgeClient

            hb = BridgeClient().last_heartbeat_metadata()
            hb_ts = hb.get("ts")
            hb_title = hb.get("project_title")
            if (
                hb
                and hb.get("stale") is False
                and isinstance(hb_ts, (int, float))
                and not isinstance(hb_ts, bool)
                and hb_ts > launched_at
                and isinstance(hb_title, str)
                and hb_title.strip()
            ):
                if _fl_title_matches_project(hb_title, flp_path, song_title=song_title, read_song_title=False):
                    return True, hb_title
        except Exception:
            log.debug("relaunch heartbeat poll failed", exc_info=True)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False, last_title
        time.sleep(min(0.25, remaining))


def relaunch_fl_project_safely(
    flp_path: str | Path,
    *,
    allow_restart: bool = False,
    fl_exe: str | Path | None = None,
    wait_close_sec: float = 10.0,
    post_close_grace_sec: float = 2.0,
    confirm_relaunch_sec: float = 0.0,
    changed_flag_fn: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Safely reload `flp_path` in FL Studio with opt-in clean restart on Windows.

    - macOS: delegates directly to `reopen_project_in_fl(flp_path)` (Apple Event).
    - Windows (`allow_restart=False`, default): never closes FL or spawns a duplicate
      instance; returns structured manual reload guidance with `restart_available=True`.
    - Windows (`allow_restart=True`): refuses if multiple FL instances are open, if any
      `TMsgForm` or `#32770` FL dialog is open, if a different project is open, if FL's
      caption or authoritative `project.changedFlag` indicates unsaved edits (failing
      closed when clean state cannot be verified), or if the executable cannot be
      verified before closing FL; otherwise posts `WM_CLOSE` to the single verified FL
      window, waits for PID exit + `post_close_grace_sec`, relaunches detached, and
      optionally polls for relaunch confirmation when `confirm_relaunch_sec > 0`.
    """
    p = Path(flp_path).expanduser()
    if p.suffix.lower() != ".flp":
        raise ValueError("flp_path must end with .flp")
    try:
        p = p.resolve()
    except OSError:
        log.debug("could not resolve flp_path %s before relaunch", p, exc_info=True)
    if not p.is_file():
        raise ValueError(f"Project file not found: {p}")
    for arg_name, raw_val, cap in (
        ("wait_close_sec", wait_close_sec, 120.0),
        ("post_close_grace_sec", post_close_grace_sec, 30.0),
        ("confirm_relaunch_sec", confirm_relaunch_sec, 120.0),
    ):
        if (
            isinstance(raw_val, bool)
            or not isinstance(raw_val, (int, float))
            or not math.isfinite(raw_val)
            or raw_val < 0
        ):
            raise ValueError(f"{arg_name} must be a finite non-negative number of seconds")
    if changed_flag_fn is not None and not callable(changed_flag_fn):
        raise ValueError("changed_flag_fn must be callable or None")
    wait_sec = min(float(wait_close_sec), 120.0)
    grace_sec = min(float(post_close_grace_sec), 30.0)
    confirm_sec = min(float(confirm_relaunch_sec), 120.0)

    if sys.platform == "darwin":
        if confirm_sec > 0:
            return reopen_project_in_fl(p, confirm_load_sec=confirm_sec)
        return reopen_project_in_fl(p)

    if sys.platform != "win32":
        return {
            "ok": False,
            "reloaded": False,
            "project_path": str(p),
            "error": f"Safe project relaunch is not supported on {sys.platform}",
        }

    if not allow_restart:
        return {
            "ok": True,
            "reloaded": False,
            "manual_reload_required": True,
            "restart_available": True,
            "guidance": reload_project_guidance(p),
        }

    from . import fl_render

    user32 = _user32()
    windows: list[tuple[int, str, str, int]] = []
    main_windows: list[tuple[int, str, int]] = []
    if user32 is not None:
        try:
            windows = _windows(user32)
            main_windows = [
                (hwnd, wtitle, pid)
                for hwnd, cls, wtitle, pid in windows
                if cls == MAIN_FORM_CLASS
            ]
        except Exception:
            log.debug("could not enumerate FL main windows for relaunch", exc_info=True)
            windows = []
            main_windows = []

    fl_pids = {pid for _hwnd, _t, pid in main_windows}
    try:
        instance_count = int(fl_render._check_fl_instance_count(fresh=True))
    except Exception:
        instance_count = 0
    was_running = bool(main_windows) or instance_count > 0

    if was_running:
        if len(main_windows) > 1 or len(fl_pids) > 1 or instance_count > 1:
            return {
                "ok": False,
                "reloaded": False,
                "error": "multiple_fl_instances",
                "instance_count": max(len(main_windows), len(fl_pids), instance_count),
                "hint": (
                    "Multiple FL Studio instances are running. Close extra instances "
                    "before clean-restarting so the wrong project is not closed."
                ),
            }

        dialogs = list(open_dialogs())
        for dlg in _fl_blocking_dialogs(fl_pids, user32=user32, windows=windows):
            if dlg not in dialogs:
                dialogs.append(dlg)
        if dialogs:
            return {
                "ok": False,
                "error": "fl_dialog_open",
                "reloaded": False,
                "open_dialogs": dialogs,
                "hint": f"Close FL Studio's open dialog(s) ({', '.join(dialogs)}) before clean-restarting.",
            }

        title = fl_main_window_title()
        if not title and main_windows and main_windows[0][1]:
            title = main_windows[0][1]
        active_stem = _fl_title_project_stem(title)
        if active_stem and not _fl_title_matches_project(title, p):
            return {
                "ok": False,
                "error": "different_project_open",
                "reloaded": False,
                "window_title": title,
                "project_path": str(p),
                "hint": (
                    f"FL Studio currently has a different project open ({title!r}), not '{p.name}'. "
                    "Switch to the target project or reload manually before clean-restarting."
                ),
            }

        if _title_indicates_unsaved_changes(title):
            return {
                "ok": False,
                "error": "unsaved_edits_in_fl",
                "reloaded": False,
                "window_title": title,
                "hint": "Save in FL Studio first before clean-restarting.",
            }

        clean_state, flag_info = _query_fl_clean_state(changed_flag_fn)
        if clean_state == "dirty":
            return {
                "ok": False,
                "error": "unsaved_edits_in_fl",
                "reloaded": False,
                "window_title": title,
                "changed_flag": flag_info,
                "hint": "Save in FL Studio first before clean-restarting (project.changedFlag is non-zero).",
            }
        if clean_state != "clean":
            return {
                "ok": False,
                "error": "cannot_verify_clean_state",
                "reloaded": False,
                "window_title": title,
                "changed_flag": flag_info,
                "hint": (
                    "Could not verify via the fLMCP Bridge that FL Studio has zero unsaved edits. "
                    "Save and reload manually via File > Recent files."
                ),
            }

    # Resolve and verify the exact executable BEFORE closing FL Studio.
    exe: Path | None = None
    if main_windows:
        running_exe = _process_image_path(main_windows[0][2])
        if running_exe is not None and running_exe.is_file():
            exe = running_exe
    if exe is None:
        if fl_exe is not None:
            exe = Path(fl_exe).expanduser()
        else:
            detected = fl_render.executable()
            exe = Path(detected).expanduser() if detected is not None else None
    if exe is None or not exe.is_file():
        return {
            "ok": False,
            "error": "fl_executable_not_found",
            "reloaded": False,
            "hint": "Set FLMCP_FL_BINARY or pass an existing fl_exe pointing to FL64.exe.",
        }

    if was_running:
        if user32 is None or not main_windows:
            return {
                "ok": False,
                "error": "fl_window_not_found",
                "reloaded": False,
                "hint": "FL Studio is running but its main window could not be found; close it manually.",
            }
        target_hwnd, _target_title, target_pid = main_windows[0]
        sync_handle = _open_process_sync_handle(target_pid)
        try:
            user32.PostMessageW(target_hwnd, WM_CLOSE, 0, 0)
            exited_via_handle = _wait_process_exit(target_pid, wait_sec, sync_handle=sync_handle)
        finally:
            _close_win32_handle(sync_handle)

        if exited_via_handle is True:
            exited = True
        elif exited_via_handle is False:
            exited = False
        else:
            deadline = time.monotonic() + wait_sec
            exited = False
            while True:
                still_has_window = False
                try:
                    still_has_window = any(
                        cls == MAIN_FORM_CLASS for _h, cls, _t, _p in _windows(user32)
                    )
                except Exception:
                    log.debug("could not check FL windows during close wait", exc_info=True)
                if not still_has_window and fl_render._check_fl_instance_count(fresh=True) == 0:
                    exited = True
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                time.sleep(min(0.1, remaining))
        if not exited:
            return {
                "ok": False,
                "error": "fl_close_timeout",
                "reloaded": False,
                "hint": "FL Studio did not close (it may have prompted to save). Finish closing or reload manually.",
            }
        if grace_sec > 0:
            time.sleep(grace_sec)

    launched_at = time.time()
    flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    try:
        proc = subprocess.Popen(
            [str(exe), str(p)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=flags,
        )
    except OSError as exc:
        return {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "reloaded": False,
            "project_path": str(p),
        }

    load_confirmed: bool | None = None
    confirmed_title: str | None = None
    if confirm_sec > 0:
        load_confirmed, confirmed_title = _confirm_relaunch_open(p, confirm_sec, launched_at)

    reloaded = load_confirmed is not False
    out: dict[str, Any] = {
        "ok": True,
        "reloaded": reloaded,
        "restarted": was_running,
        "restart_launched": True,
        "load_confirmed": load_confirmed,
        "executable": str(exe),
        "project_path": str(p),
        "pid": getattr(proc, "pid", None),
    }
    if confirmed_title is not None:
        out["window_title"] = confirmed_title
    if load_confirmed is False:
        out["hint"] = (
            f"Launched FL Studio for '{p.name}', but did not confirm the project finished loading "
            f"within {confirm_sec:g}s."
        )
    return out
