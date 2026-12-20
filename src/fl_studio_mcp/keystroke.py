"""Send Ctrl+Alt+Y to the FL Studio window to fire the companion piano-roll pyscript.

Strategy: find the FL Studio foreground window, bring it to front, send the
hotkey via Win32 SendInput. Requires pywin32 on Windows; on other platforms
falls back to a no-op and relies on user pressing the hotkey manually.
"""

from __future__ import annotations

import logging
import sys
import time

log = logging.getLogger("fl_studio_mcp.keystroke")

HOTKEY_NAME = "Ctrl+Alt+Y (Win) / Cmd+Opt+Y (Mac)"
MAIN_FORM_CLASS = "TFruityLoopsMainForm"


# The canonical request/state file locations and the state-polling helpers live
# in `file_bridge` (single source of truth). These thin wrappers are kept for
# back-compat with any code / docs that referenced them here.

def request_file():
    from .file_bridge import REQUEST_FILE
    return REQUEST_FILE


def state_file():
    from .file_bridge import STATE_FILE
    return STATE_FILE


def clear_state() -> None:
    from .file_bridge import clear_state as _clear_state
    _clear_state()


def wait_for_state(deadline_sec: float = 3.0) -> dict | None:
    """Poll for the state file produced by the piano-roll pyscript."""
    from .file_bridge import wait_for_state as _wait_for_state
    return _wait_for_state(deadline_sec)


def send_hotkey_windows() -> bool:
    """Find FL Studio's main window (TFruityLoopsMainForm) and send Ctrl+Alt+Y.

    Returns True only when FL Studio's main window is verified as the foreground
    window and all SendInput keyboard events are delivered.
    """
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        import ctypes.wintypes as w

        user32 = ctypes.WinDLL("user32", use_last_error=True)

        WNDENUMPROC = ctypes.WINFUNCTYPE(w.BOOL, w.HWND, w.LPARAM)
        user32.EnumWindows.argtypes = [WNDENUMPROC, w.LPARAM]
        user32.EnumWindows.restype = w.BOOL
        user32.IsWindowVisible.argtypes = [w.HWND]
        user32.IsWindowVisible.restype = w.BOOL
        user32.GetClassNameW.argtypes = [w.HWND, w.LPWSTR, ctypes.c_int]
        user32.GetClassNameW.restype = ctypes.c_int
        user32.IsIconic.argtypes = [w.HWND]
        user32.IsIconic.restype = w.BOOL
        user32.ShowWindow.argtypes = [w.HWND, ctypes.c_int]
        user32.ShowWindow.restype = w.BOOL
        user32.SetForegroundWindow.argtypes = [w.HWND]
        user32.SetForegroundWindow.restype = w.BOOL
        user32.GetForegroundWindow.argtypes = []
        user32.GetForegroundWindow.restype = w.HWND

        # 1) Match ONLY FL Studio's main window class (never by window title substring).
        target_hwnd = [0]

        def _enum(hwnd, _):
            if not user32.IsWindowVisible(hwnd):
                return 1
            cls_buf = ctypes.create_unicode_buffer(256)
            if not user32.GetClassNameW(hwnd, cls_buf, len(cls_buf)):
                return 1
            if cls_buf.value == MAIN_FORM_CLASS:
                target_hwnd[0] = hwnd
                return 0
            return 1

        user32.EnumWindows(WNDENUMPROC(_enum), 0)
        hwnd = target_hwnd[0]
        if not hwnd:
            log.warning("FL Studio main window (%s) not found for keystroke", MAIN_FORM_CLASS)
            return False

        # 2) Restore only if minimized, bring to foreground, and verify focus before SendInput.
        if user32.IsIconic(hwnd):
            user32.ShowWindow(hwnd, 9)  # SW_RESTORE
        user32.SetForegroundWindow(hwnd)
        time.sleep(0.08)
        if user32.GetForegroundWindow() != hwnd:
            log.warning("FL Studio window did not become foreground; refusing to send Ctrl+Alt+Y")
            return False

        # 3) SendInput key combo Ctrl+Alt+Y (explicit 64-bit-safe ULONG_PTR via c_size_t).
        VK_CONTROL = 0x11
        VK_MENU = 0x12  # alt
        VK_Y = 0x59
        KEYEVENTF_KEYUP = 0x0002
        INPUT_KEYBOARD = 1

        class KEYBDINPUT(ctypes.Structure):
            _fields_ = [
                ("wVk", w.WORD),
                ("wScan", w.WORD),
                ("dwFlags", w.DWORD),
                ("time", w.DWORD),
                ("dwExtraInfo", ctypes.c_size_t),
            ]

        class MOUSEINPUT(ctypes.Structure):
            _fields_ = [
                ("dx", w.LONG),
                ("dy", w.LONG),
                ("mouseData", w.DWORD),
                ("dwFlags", w.DWORD),
                ("time", w.DWORD),
                ("dwExtraInfo", ctypes.c_size_t),
            ]

        class HARDWAREINPUT(ctypes.Structure):
            _fields_ = [("uMsg", w.DWORD), ("wParamL", w.WORD), ("wParamH", w.WORD)]

        class _UNION(ctypes.Union):
            _fields_ = [("ki", KEYBDINPUT), ("mi", MOUSEINPUT), ("hi", HARDWAREINPUT)]

        class INPUT(ctypes.Structure):
            _fields_ = [("type", w.DWORD), ("u", _UNION)]

        def make_input(vk, up=False):
            i = INPUT()
            i.type = INPUT_KEYBOARD
            i.u.ki = KEYBDINPUT(vk, 0, KEYEVENTF_KEYUP if up else 0, 0, 0)
            return i

        seq = [
            make_input(VK_CONTROL, up=False),
            make_input(VK_MENU, up=False),
            make_input(VK_Y, up=False),
            make_input(VK_Y, up=True),
            make_input(VK_MENU, up=True),
            make_input(VK_CONTROL, up=True),
        ]
        arr = (INPUT * len(seq))(*seq)
        user32.SendInput.argtypes = [w.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
        user32.SendInput.restype = w.UINT
        sent = user32.SendInput(len(seq), arr, ctypes.sizeof(INPUT))
        return sent == len(seq)
    except Exception as e:
        log.warning("keystroke failed: %s", e)
        return False
