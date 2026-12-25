"""Server-side handling of FL's modal dialogs (no FL or real windows needed)."""

from __future__ import annotations

from fl_studio_mcp import bridge_client, fl_windows
from fl_studio_mcp.tools import automation, transport


class Registrar:
    """Collects tool functions the way ToolRegistrar would, without an MCP app."""

    def __init__(self):
        self.tools = {}

    def _decorator(self, *_args, **_kwargs):
        def wrap(fn):
            self.tools[fn.__name__] = fn
            return fn
        return wrap

    read = write = _decorator


class FakeClient:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def call(self, action, **params):
        self.calls.append((action, params))
        return dict(self.result)


def _fake_prompt(monkeypatch, buttons):
    """A record prompt whose TQuickFocusBtn children sit at the given tops."""
    clicked = []
    prompt = 100
    children = [(200 + i, fl_windows.BUTTON_CLASS, "", 1) for i in range(len(buttons))]
    tops = {200 + i: top for i, top in enumerate(buttons)}
    monkeypatch.setattr(fl_windows.sys, "platform", "win32")
    monkeypatch.setattr(fl_windows, "_user32", lambda: object())
    monkeypatch.setattr(fl_windows, "_fl_dialogs",
                        lambda _u: [(prompt, fl_windows.RECORD_PROMPT_TITLE)])
    monkeypatch.setattr(fl_windows, "_windows", lambda _u, parent=None: children)
    monkeypatch.setattr(fl_windows, "_top", lambda _u, hwnd: tops[hwnd])
    monkeypatch.setattr(fl_windows, "_click", lambda _u, hwnd: clicked.append(hwnd))
    return clicked


def test_answer_record_prompt_clicks_button_by_vertical_order(monkeypatch):
    # Enumeration order differs from screen order; the third from the top wins.
    clicked = _fake_prompt(monkeypatch, [300, 100, 500, 200, 400])
    assert fl_windows.answer_record_prompt(wait=0) == "Notes and automation"
    assert clicked == [200]   # tops sorted: 100, 200, 300 (hwnd 200), 400, 500


def test_answer_record_prompt_refuses_unexpected_layout(monkeypatch):
    clicked = _fake_prompt(monkeypatch, [100, 200, 300])
    assert fl_windows.answer_record_prompt(wait=0) is None
    assert clicked == []


def test_answer_record_prompt_without_prompt(monkeypatch):
    monkeypatch.setattr(fl_windows.sys, "platform", "win32")
    monkeypatch.setattr(fl_windows, "_user32", lambda: object())
    monkeypatch.setattr(fl_windows, "_fl_dialogs", lambda _u: [(1, "Confirm")])
    assert fl_windows.answer_record_prompt(wait=0) is None


def test_dialog_helpers_are_inert_off_windows(monkeypatch):
    monkeypatch.setattr(fl_windows.sys, "platform", "linux")
    assert fl_windows.macos_accessibility_trusted() is False
    assert fl_windows.open_dialogs() == []
    assert fl_windows.answer_record_prompt(wait=0) is None


def test_mac_dialog_helpers_respect_accessibility_and_dismiss_record_prompt(monkeypatch):
    from subprocess import CompletedProcess

    monkeypatch.setattr(fl_windows.sys, "platform", "darwin")
    monkeypatch.setattr(fl_windows, "macos_accessibility_trusted", lambda: False)
    called = []
    monkeypatch.setattr(fl_windows.subprocess, "run", lambda *a, **kw: called.append(a))
    assert fl_windows.open_dialogs() == []
    assert fl_windows.answer_record_prompt(wait=0) is None
    assert called == []

    monkeypatch.setattr(fl_windows, "macos_accessibility_trusted", lambda: True)
    monkeypatch.setattr(
        fl_windows.subprocess,
        "run",
        lambda args, **kw: CompletedProcess(args, 0, "Recording\nConfirm\n", ""),
    )
    assert fl_windows.open_dialogs() == ["Recording", "Confirm"]

    seen_calls = []

    def fake_answer(args, **kw):
        seen_calls.append(args)
        return CompletedProcess(args, 0, "clicked\n", "")

    monkeypatch.setattr(fl_windows.subprocess, "run", fake_answer)
    assert fl_windows.answer_record_prompt(wait=0.1) == "Notes and automation"
    assert seen_calls[0][-1] == "Notes and automation"
    assert "AXCloseButton" in seen_calls[0][2]
    assert fl_windows.answer_record_prompt(choice=99, wait=0) is None

    monkeypatch.setattr(
        fl_windows.subprocess,
        "run",
        lambda args, **kw: CompletedProcess(args, 0, "unexpected_layout\n", ""),
    )
    assert fl_windows.answer_record_prompt(wait=0.1) is None


def test_unsafe_error_names_open_dialog(monkeypatch):
    monkeypatch.setattr(fl_windows, "open_dialogs", lambda: ["Recording"])
    message = bridge_client._explain("Operation unsafe at current time")
    assert "'Recording'" in message
    assert bridge_client._explain("bad channel") == "bad channel"


def test_unsafe_error_without_dialog_says_busy(monkeypatch):
    monkeypatch.setattr(fl_windows, "open_dialogs", lambda: [])
    assert "busy" in bridge_client._explain("Operation unsafe at current time")


def test_automation_answers_record_prompt(monkeypatch):
    client = FakeClient({"ok": True, "mode": "async"})
    monkeypatch.setattr(automation, "get_client", lambda: client)
    choices = []
    monkeypatch.setattr(fl_windows, "answer_record_prompt",
                        lambda choice: choices.append(choice) or fl_windows.RECORD_PROMPT_CHOICES[choice])
    result = automation._record("automation.recordMixerVolume", track=1, points=[])
    assert client.calls == [("automation.recordMixerVolume", {"track": 1, "points": []})]
    assert choices == [fl_windows.NOTES_AND_AUTOMATION]
    assert "Notes and automation" in result["record_prompt"]


def test_automation_leaves_prompt_alone_on_bridge_error(monkeypatch):
    monkeypatch.setattr(automation, "get_client", lambda: FakeClient({"ok": False, "error": "no points"}))
    monkeypatch.setattr(fl_windows, "answer_record_prompt",
                        lambda choice: (_ for _ in ()).throw(AssertionError("must not answer")))
    assert "record_prompt" not in automation._record("automation.recordTempo", points=[])


def test_automation_without_prompt_adds_nothing(monkeypatch):
    monkeypatch.setattr(automation, "get_client", lambda: FakeClient({"ok": True}))
    monkeypatch.setattr(fl_windows, "answer_record_prompt", lambda choice: None)
    assert automation._record("automation.recordTempo", points=[]) == {"ok": True}


def test_transport_record_reports_open_prompt(monkeypatch):
    registrar = Registrar()
    transport.register(registrar)
    monkeypatch.setattr(transport, "get_client", lambda: FakeClient({"ok": True}))
    monkeypatch.setattr(transport, "_dialogs_soon", lambda wait=0.5: ["Recording"])
    result = registrar.tools["transport_record"]()
    assert result["record_prompt_open"] is True and "hint" in result

    monkeypatch.setattr(transport, "_dialogs_soon", lambda wait=0.5: [])
    assert registrar.tools["transport_record"]() == {"ok": True}


def test_script_steps_count_from_the_end_of_the_merged_sorted_list():
    names = ["Arpeggiator", "Euclidean", "Humanize", "Note repeater sprinkler",
             "Select by velocity and more", "ComposeWithLLM"]
    assert fl_windows.script_steps_from_end("ComposeWithLLM", names) == 5
    assert fl_windows.script_steps_from_end("Select by velocity and more", names) == 1
    assert fl_windows.script_steps_from_end("arpeggiator", names) == 6
    # FL lists duplicate names. Avoid choosing an ambiguous script.
    assert fl_windows.script_steps_from_end("ComposeWithLLM", names + ["ComposeWithLLM"]) is None
    assert fl_windows.script_steps_from_end("Missing", names) is None


def test_piano_roll_scripts_lists_pyscripts_of_existing_folders(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "One.pyscript").write_text("")
    (tmp_path / "a" / "notes.txt").write_text("")
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "Two.pyscript").write_text("")
    found = fl_windows.piano_roll_scripts(tmp_path / "a", tmp_path / "b", tmp_path / "missing")
    assert sorted(found) == ["One", "Two"]


def test_run_piano_roll_script_is_a_no_op_on_linux(monkeypatch):
    monkeypatch.setattr(fl_windows.sys, "platform", "linux")
    monkeypatch.setattr(fl_windows, "_user32", lambda: None)
    assert fl_windows.run_piano_roll_script("ComposeWithLLM", ".") == {
        "ok": False, "reason": "automatic triggering unavailable on this platform"}


def test_menu_promotes_only_single_direct_script_and_counts_duplicate_labels(tmp_path):
    def add(name):
        p = tmp_path/(name+".pyscript")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()
    for name in ("ComposeWithLLM", "Zed", "Singleton/Zed", "Tools/A", "Tools/B", "Outer/Inner/Q"):
        add(name)
    names = fl_windows.piano_roll_scripts(tmp_path)
    assert sorted(names) == ["ComposeWithLLM", "Zed", "Zed"]
    assert fl_windows.script_steps_from_end("ComposeWithLLM", names) == 3
    assert fl_windows.script_steps_from_end("Zed", names) is None

def test_mac_piano_roll_trigger(monkeypatch):
    from subprocess import CompletedProcess, TimeoutExpired

    monkeypatch.setattr(fl_windows.sys, "platform", "darwin")
    monkeypatch.setattr(fl_windows, "macos_accessibility_trusted", lambda: True)

    seen = []

    def run_ax_hit(args, **kw):
        seen.append(args)
        assert args[:2] == ["/usr/bin/osascript", "-e"] and kw["timeout"] == 2
        assert args[-3:] == ["--", "ComposeWithLLM", "1"]
        assert "frontmost" in args[2] and "command down, option down" in args[2]
        assert "menu bar 1" in args[2] and "every menu item" in args[2]
        assert 'application processes whose bundle identifier is "com.image-line.flstudio"' in args[2]
        assert args[2].index("(count of matches) is 0") < args[2].index("item 1 of matches")
        return CompletedProcess(args, 0, "ax_menu_named\n", "")

    monkeypatch.setattr(fl_windows.subprocess, "run", run_ax_hit)
    ax_res = fl_windows.run_piano_roll_script("ComposeWithLLM.pyscript", ".")
    assert ax_res["ok"] is True
    assert ax_res["trigger"] == "menu"
    assert ax_res["method"] == "ax_menu_named"
    assert ax_res["deterministic"] is True
    assert ax_res["script_name"] == "ComposeWithLLM"
    assert ax_res["ax_checked"] is True
    assert "Tools > Scripts > ComposeWithLLM" in ax_res["manual_hint"]

    # When FL's AX hierarchy does not expose the named menu item, fall back cleanly to Cmd+Opt+Y
    monkeypatch.setattr(
        fl_windows.subprocess,
        "run",
        lambda args, **kw: CompletedProcess(args, 0, "hotkey\n", ""),
    )
    fallback_res = fl_windows.run_piano_roll_script("ComposeWithLLM", ".")
    assert fallback_res["ok"] is True
    assert fallback_res["trigger"] == "hotkey"
    assert fallback_res["method"] == "hotkey_last_script"
    assert fallback_res["deterministic"] is False
    assert fallback_res["script_name"] == "ComposeWithLLM"
    assert fallback_res["ax_checked"] is True
    assert "Tools > Scripts > ComposeWithLLM" in fallback_res["manual_hint"]

    # When Accessibility is not trusted, skip AX lookup (`tryAx = "0"`) and report `ax_checked=False`
    monkeypatch.setattr(fl_windows, "macos_accessibility_trusted", lambda: False)
    untrusted_args = []

    def run_untrusted(args, **kw):
        untrusted_args.append(args)
        return CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(fl_windows.subprocess, "run", run_untrusted)
    untrusted_res = fl_windows.run_piano_roll_script("ComposeWithLLM", ".")
    assert untrusted_args[0][-2:] == ["ComposeWithLLM", "0"]
    assert untrusted_res["ok"] is True
    assert untrusted_res["trigger"] == "hotkey"
    assert untrusted_res["method"] == "hotkey_last_script"
    assert untrusted_res["deterministic"] is False
    assert untrusted_res["ax_checked"] is False

    # All macOS failure modes return structured `manual_required` diagnostics without leaking raw stderr
    monkeypatch.setattr(fl_windows, "macos_accessibility_trusted", lambda: True)
    for raw, actionable in (
        ("execution error: foo is not allowed assistive access. (-1719)", "Allow Accessibility"),
        ("System Events got an error: Invalid index. (-1719)", "Open FL Studio"),
        ("System Events got an error: Can't get process \"FL Studio\". (-1719)", "Open FL Studio"),
        ("FL Studio is not running", "Open FL Studio"),
        ("System Events got an error. (-1719)", "Open FL Studio"),
        ("System Events ne peut pas obtenir le processus. (-1719)", "Open FL Studio"),
        ("System Events got an error. (-25211)", "Allow Accessibility"),
        ("System Events got an error: not allowed to send keystrokes.", "Allow Accessibility"),
        ("System Events got an error. (1002)", "Allow Accessibility"),
        ("FL Studio is not frontmost", "Bring FL Studio to the front"),
        ("Not authorized to send Apple events to System Events. (-1743)", "Privacy & Security > Automation"),
        ("osascript: unknown error", "Run ComposeWithLLM"),
    ):
        monkeypatch.setattr(fl_windows.subprocess, "run", lambda *a, **kw: CompletedProcess(a, 1, "", raw))
        result = fl_windows.run_piano_roll_script("ComposeWithLLM", ".")
        assert not result["ok"] and actionable in result["reason"] and raw not in result["reason"]
        assert result["method"] == "manual_required"
        assert result["deterministic"] is False
        assert result["script_name"] == "ComposeWithLLM"
        assert result["ax_checked"] is True
        assert "ComposeWithLLM" in result["manual_hint"]

    def timeout(*a, **kw):
        raise TimeoutExpired("osascript", 2)

    monkeypatch.setattr(fl_windows.subprocess, "run", timeout)
    t_res = fl_windows.run_piano_roll_script("ComposeWithLLM", ".")
    assert not t_res["ok"] and "permission prompt" in t_res["reason"]
    assert t_res["method"] == "manual_required" and t_res["deterministic"] is False

    def failed(*a, **kw):
        raise OSError("raw osascript failure")

    monkeypatch.setattr(fl_windows.subprocess, "run", failed)
    f_res = fl_windows.run_piano_roll_script("ComposeWithLLM", ".")
    assert not f_res["ok"] and "Could not start macOS shortcut automation" in f_res["reason"]
    assert f_res["method"] == "manual_required" and f_res["deterministic"] is False


def test_audition_duration_sends_note_off_on_server(monkeypatch):
    import time
    from fl_studio_mcp.tools import channels

    registrar = Registrar()
    channels.register(registrar)
    client = FakeClient({"triggered": True})
    sleeps = []
    monkeypatch.setattr(channels, "get_client", lambda: client)
    monkeypatch.setattr(time, "sleep", sleeps.append)
    play = registrar.tools["channel_trigger_note"]
    assert play(3, 42, duration_ms=8000)["duration_ms"] == 5000
    assert play(3, 42, duration_ms=20)["note_off_sent"]
    play(3, 42, duration_ms=0)
    play(3, 42, velocity=0, duration_ms=5000)
    assert sleeps == [5, .02]
    assert [p["velocity"] for a, p in client.calls] == [100, 0, 100, 0, 100, 0]
    assert all(a == "channels.triggerNote" and (p["index"], p["note"]) == (3, 42)
               for a, p in client.calls)


def test_scaled_tools_icon_point_scaling_dpi_fallback_and_clamping():
    # 100%, 150%, 200% scaling from caption height.
    assert fl_windows.scaled_tools_icon_point(500, 23) == (33, 11)
    assert fl_windows.scaled_tools_icon_point(750, 35) == (round(33 * 35 / 23), round(11 * 35 / 23))
    assert fl_windows.scaled_tools_icon_point(1000, 46, dpi=192) == (66, 22)

    # Fallback to dpi / 96.0 when caption_height <= 0.
    assert fl_windows.scaled_tools_icon_point(400, 0, dpi=144) == (50, 16)
    assert fl_windows.scaled_tools_icon_point(400, -4, dpi=192) == (66, 22)
    assert fl_windows.scaled_tools_icon_point(400, 0, dpi=None) == (33, 11)

    # Clamped cleanly inside (1..caption_width-1, 1..caption_height-1).
    assert fl_windows.scaled_tools_icon_point(20, 23) == (19, 11)
    assert fl_windows.scaled_tools_icon_point(2, 2) == (1, 1)
    assert fl_windows.scaled_tools_icon_point(1, 1) == (0, 0)

    # [R2-M8] Non-finite or <=0 dpi and non-positive bounds never raise OverflowError / ValueError.
    for bad_dpi in (0, -96, float("nan"), float("inf"), float("-inf"), True):
        assert fl_windows.scaled_tools_icon_point(400, 0, dpi=bad_dpi) == (33, 11)
    assert fl_windows.scaled_tools_icon_point(0, 0, dpi=None) == (33, 11)
    assert fl_windows.scaled_tools_icon_point(-20, -10, dpi=144) == (50, 16)


def test_rect_returns_none_when_get_window_rect_fails():
    class FailingUser32:
        def GetWindowRect(self, _hwnd, _rect_ptr):
            return 0

    assert fl_windows._rect(FailingUser32(), 123) is None
    assert fl_windows._tools_icon_coords(FailingUser32(), 123) == (33, 11)


def test_mac_piano_roll_trigger_disables_hotkey_fallback(monkeypatch):
    from subprocess import CompletedProcess

    monkeypatch.setattr(fl_windows.sys, "platform", "darwin")
    monkeypatch.setattr(fl_windows, "macos_accessibility_trusted", lambda: True)
    seen = []

    def fake_run(args, **kw):
        seen.append(args)
        return CompletedProcess(args, 0, "menu_not_found\n", "")

    monkeypatch.setattr(fl_windows.subprocess, "run", fake_run)
    res = fl_windows.run_piano_roll_script("ComposeWithLLM", ".", allow_hotkey_fallback=False)
    assert res["ok"] is False
    assert res["method"] == "manual_required"
    assert "command down, option down" not in seen[0][2]


def test_tools_icon_coords_queries_get_dpi_for_window_when_present(monkeypatch):
    class WithDpi:
        def __init__(self):
            self.seen = []

        def GetDpiForWindow(self, hwnd):
            self.seen.append(hwnd)
            return 144

    u_dpi = WithDpi()
    monkeypatch.setattr(fl_windows, "_rect", lambda _u, _h: (100, 200, 500, 200))  # height == 0
    assert fl_windows._tools_icon_coords(u_dpi, 77) == (50, 16)
    assert u_dpi.seen == [77]

    # Missing GetDpiForWindow (older Windows or mock) falls back safely without raising.
    assert fl_windows._tools_icon_coords(object(), 77) == (33, 11)


def test_run_piano_roll_script_uses_scaled_tools_icon_coords(tmp_path, monkeypatch):
    user_scripts = tmp_path / "user"
    sys_scripts = tmp_path / "fl" / "System" / "Config" / "Piano roll scripts"
    user_scripts.mkdir(parents=True)
    sys_scripts.mkdir(parents=True)
    (user_scripts / "ComposeWithLLM.pyscript").write_text("", encoding="utf-8")

    posted = []

    class FakeUser32:
        def IsWindowVisible(self, _hwnd):
            return True

        def GetParent(self, hwnd):
            return 20 if hwnd == 30 else 0

        def GetDpiForWindow(self, _hwnd):
            return 192

        def PostMessageW(self, hwnd, msg, wparam, lparam):
            posted.append((hwnd, msg, wparam, lparam))
            return 1

    popup_state = iter([set(), set(), {99}])
    monkeypatch.setattr(fl_windows.sys, "platform", "win32")
    monkeypatch.setattr(fl_windows, "_user32", lambda: FakeUser32())
    monkeypatch.setattr(fl_windows, "_process_dir", lambda _pid: tmp_path / "fl")
    monkeypatch.setattr(
        fl_windows,
        "_windows",
        lambda _u, parent=None: (
            [(10, fl_windows.MAIN_FORM_CLASS, "FL Studio 2026", 42)]
            if parent is None
            else [(20, fl_windows.PIANO_ROLL_FORM_CLASS, "Piano roll - Lead", 42)]
            if parent == 10
            else [(30, fl_windows.CAPTION_CLASS, "", 42)]
        ),
    )
    monkeypatch.setattr(fl_windows, "_rect", lambda _u, _h: (0, 0, 800, 46))  # 200% height
    monkeypatch.setattr(fl_windows, "_popup_menus", lambda _u, _p: next(popup_state, {99}))

    res = fl_windows.run_piano_roll_script("ComposeWithLLM", user_scripts, wait=0.1)
    assert res == {"ok": True, "steps": 1}
    click_msgs = [lp for hwnd, msg, _wp, lp in posted if hwnd == 30 and msg == fl_windows.WM_LBUTTONDOWN]
    assert len(click_msgs) == 1
    x = click_msgs[0] & 0xFFFF
    y = (click_msgs[0] >> 16) & 0xFFFF
    assert (x, y) == (66, 22)


def test_answer_record_prompt_localized_fallback_and_false_positive_guards(monkeypatch):
    def _column_rects(tops, *, left=10, width=260, height=40):
        return {hwnd: (left, top, left + width, top + height) for hwnd, top in tops.items()}

    def run_scenario(
        dialogs,
        children_by_hwnd,
        rects,
        *,
        visible_hwnds=None,
        choice=fl_windows.NOTES_AND_AUTOMATION,
    ):
        clicked = []

        class FakeUser32:
            def IsWindowVisible(self, hwnd):
                return True if visible_hwnds is None else (hwnd in visible_hwnds)

        monkeypatch.setattr(fl_windows.sys, "platform", "win32")
        monkeypatch.setattr(fl_windows, "_user32", lambda: FakeUser32())
        monkeypatch.setattr(fl_windows, "_fl_dialogs", lambda _u: dialogs)
        monkeypatch.setattr(fl_windows, "_windows", lambda _u, parent=None: children_by_hwnd[parent])
        monkeypatch.setattr(fl_windows, "_rect", lambda _u, hwnd: rects.get(hwnd))
        monkeypatch.setattr(fl_windows, "_top", lambda _u, hwnd: rects[hwnd][1])
        monkeypatch.setattr(fl_windows, "_click", lambda _u, hwnd: clicked.append(hwnd))
        res = fl_windows.answer_record_prompt(choice=choice, wait=0)
        return res, clicked

    # Localized French/German/Japanese title with 5 visible, untitled, non-overlapping single-column buttons.
    five_btns = [(200 + i, fl_windows.BUTTON_CLASS, "", 1) for i in range(5)]
    tops_unsorted = {200: 300, 201: 100, 202: 500, 203: 200, 204: 400}
    rects_unsorted = _column_rects(tops_unsorted)
    res, clicked = run_scenario([(100, "Enregistrement")], {100: five_btns}, rects_unsorted)
    assert res == "Notes and automation"
    assert clicked == [200]  # 3rd from top (100, 200, 300, 400, 500)

    # Exact English title match still takes priority even if another localized dialog exists.
    other_btns = [(300 + i, fl_windows.BUTTON_CLASS, "", 1) for i in range(5)]
    rects_both = {**rects_unsorted, **_column_rects({300 + i: 100 + i * 50 for i in range(5)})}
    res, clicked = run_scenario(
        [(100, "Enregistrement"), (101, fl_windows.RECORD_PROMPT_TITLE)],
        {100: five_btns, 101: other_btns},
        rects_both,
    )
    assert res == "Notes and automation"
    assert clicked == [302]

    # [R2-H5] Rejects 5 buttons when any button is hidden (invisible).
    res, clicked = run_scenario(
        [(100, "Enregistrement")],
        {100: five_btns},
        rects_unsorted,
        visible_hwnds={200, 201, 202, 203},
    )
    assert res is None and clicked == []

    # [R2-H5] Ignores an extra hidden button so 5 visible valid buttons still match.
    six_btns = [*five_btns, (299, fl_windows.BUTTON_CLASS, "Hidden", 1)]
    res, clicked = run_scenario(
        [(100, "Enregistrement")],
        {100: six_btns},
        rects_unsorted,
        visible_hwnds={200, 201, 202, 203, 204},
    )
    assert res == "Notes and automation" and clicked == [200]

    # [R2-H5] Rejects buttons with non-empty window text (FL Recording prompt buttons are owner-drawn / untitled).
    labeled_btns = [*five_btns[:4], (204, fl_windows.BUTTON_CLASS, "Cancel", 1)]
    res, clicked = run_scenario([(100, "Enregistrement")], {100: labeled_btns}, rects_unsorted)
    assert res is None and clicked == []

    # [R2-H5] Rejects overlapping vertical rects (bottom > next.top).
    overlapping_rects = _column_rects({200 + i: 100 + i * 30 for i in range(5)}, height=45)
    res, clicked = run_scenario([(100, "Enregistrement")], {100: five_btns}, overlapping_rects)
    assert res is None and clicked == []

    # [R2-H5] Rejects non-single-column misaligned lefts or mismatched widths.
    misaligned_left = dict(rects_unsorted)
    misaligned_left[204] = (60, 400, 320, 440)  # left shifted by 50 > 16
    res, clicked = run_scenario([(100, "Enregistrement")], {100: five_btns}, misaligned_left)
    assert res is None and clicked == []

    mismatched_width = dict(rects_unsorted)
    mismatched_width[204] = (10, 400, 120, 440)  # width 110 vs 260 (diff 150 > 24)
    res, clicked = run_scenario([(100, "Enregistrement")], {100: five_btns}, mismatched_width)
    assert res is None and clicked == []

    # [R2-H5] Rejects known non-Recording dialog titles even if button geometry matches.
    for excluded_title in ("Confirm", "WARNING", "Error", "FL Studio", "Save", "Open", "Information"):
        res, clicked = run_scenario([(100, excluded_title)], {100: five_btns}, rects_unsorted)
        assert res is None and clicked == [], excluded_title

    # [R2-H5] Rejects when GetWindowRect fails (_rect returns None).
    missing_rect = dict(rects_unsorted)
    missing_rect.pop(202)
    res, clicked = run_scenario([(100, "Enregistrement")], {100: five_btns}, missing_rect)
    assert res is None and clicked == []

    # Rejects 5 buttons laid out horizontally (non-increasing tops).
    rects_horiz = _column_rects({200 + i: 200 for i in range(5)})
    res, clicked = run_scenario([(100, "Dialog")], {100: five_btns}, rects_horiz)
    assert res is None and clicked == []

    # Rejects dialog with any file-dialog, list, or edit child control.
    for bad_cls in ("SysListView32", "DUIViewWndClassName", "SHELLDLL_DefView", "Edit", "TEdit"):
        mixed = [*five_btns, (299, bad_cls, "", 1)]
        res, clicked = run_scenario([(100, "Enregistrement")], {100: mixed}, rects_unsorted)
        assert res is None and clicked == [], bad_cls

    # Rejects ambiguous case when two localized dialogs both match.
    res, clicked = run_scenario(
        [(100, "Aufnahme"), (101, "Enregistrement")],
        {100: five_btns, 101: other_btns},
        rects_both,
    )
    assert res is None and clicked == []

    # Rejects localized dialog with wrong button count (e.g. Error / Confirm dialog).
    res, clicked = run_scenario([(100, "Fehler")], {100: five_btns[:2]}, _column_rects({200: 100, 201: 200}))
    assert res is None and clicked == []


def test_caption_filtering_skips_hidden_and_non_positive_bounds(tmp_path, monkeypatch):
    """[R2-M8] run_piano_roll_script and piano_roll_trigger_diagnostics require visible positive-sized TNewCaption."""
    user_scripts = tmp_path / "user"
    sys_scripts = tmp_path / "fl" / "System" / "Config" / "Piano roll scripts"
    user_scripts.mkdir(parents=True)
    sys_scripts.mkdir(parents=True)
    (user_scripts / "ComposeWithLLM.pyscript").write_text("", encoding="utf-8")

    class FakeUser32:
        def __init__(self, visible):
            self._visible = visible

        def IsWindowVisible(self, hwnd):
            return hwnd in self._visible

        def GetParent(self, hwnd):
            return 20 if hwnd in (30, 31, 32) else 0

        def GetDpiForWindow(self, _hwnd):
            return 96

        def PostMessageW(self, *_a):
            return 1

    captions = [
        (30, fl_windows.CAPTION_CLASS, "", 42),  # hidden
        (31, fl_windows.CAPTION_CLASS, "", 42),  # zero-height
        (32, fl_windows.CAPTION_CLASS, "", 42),  # valid
    ]
    rects = {30: (0, 0, 600, 23), 31: (0, 5, 600, 5), 32: (0, 10, 600, 33)}

    monkeypatch.setattr(fl_windows.sys, "platform", "win32")
    monkeypatch.setattr(fl_windows, "_process_dir", lambda _pid: tmp_path / "fl")
    monkeypatch.setattr(fl_windows, "open_dialogs", lambda: [])
    monkeypatch.setattr(fl_windows, "_rect", lambda _u, h: rects.get(h))
    monkeypatch.setattr(
        fl_windows,
        "_windows",
        lambda _u, parent=None: (
            [(10, fl_windows.MAIN_FORM_CLASS, "FL Studio 2026", 42)]
            if parent is None
            else [(20, fl_windows.PIANO_ROLL_FORM_CLASS, "Piano roll - Lead", 42)]
            if parent == 10
            else captions
        ),
    )

    # Skips hidden (30) and zero-height (31), selects valid visible caption (32).
    monkeypatch.setattr(fl_windows, "_user32", lambda: FakeUser32({10, 20, 31, 32}))
    diag_ok = fl_windows.piano_roll_trigger_diagnostics()
    assert diag_ok["caption_found"] is True and diag_ok["caption_height"] == 23 and diag_ok["can_trigger"] is True

    # When only hidden/zero-height captions exist -> caption_found=False, can_trigger=False.
    monkeypatch.setattr(fl_windows, "_user32", lambda: FakeUser32({10, 20, 31}))
    diag_bad = fl_windows.piano_roll_trigger_diagnostics()
    assert diag_bad["piano_roll_visible"] is True
    assert diag_bad["caption_found"] is False
    assert diag_bad["can_trigger"] is False

    res_bad = fl_windows.run_piano_roll_script("ComposeWithLLM", user_scripts, wait=0.05)
    assert res_bad["ok"] is False and "caption bar" in res_bad["reason"]


def test_piano_roll_trigger_diagnostics_windows_macos_and_linux(monkeypatch):
    import json
    from subprocess import CompletedProcess

    # Windows: FL open, Piano Roll visible, DPI 144, no dialogs.
    class FakeUser32:
        def IsWindowVisible(self, _hwnd):
            return True

        def GetParent(self, hwnd):
            return 20 if hwnd == 30 else 0

        def GetDpiForWindow(self, _hwnd):
            return 144

    monkeypatch.setattr(fl_windows.sys, "platform", "win32")
    monkeypatch.setattr(fl_windows, "_user32", lambda: FakeUser32())
    monkeypatch.setattr(
        fl_windows,
        "_windows",
        lambda _u, parent=None: (
            [(10, fl_windows.MAIN_FORM_CLASS, "Beat.flp - FL Studio 2026", 42)]
            if parent is None
            else [(20, fl_windows.PIANO_ROLL_FORM_CLASS, "Piano roll - Kick", 42)]
            if parent == 10
            else [(30, fl_windows.CAPTION_CLASS, "", 42)]
        ),
    )
    monkeypatch.setattr(fl_windows, "_rect", lambda _u, _h: (0, 0, 600, 35))
    monkeypatch.setattr(fl_windows, "open_dialogs", lambda: [])
    diag = fl_windows.piano_roll_trigger_diagnostics()
    json.dumps(diag)
    assert diag["platform"] == "win32"
    assert diag["fl_window_found"] is True and diag["piano_roll_visible"] is True
    assert diag["caption_found"] is True and diag["caption_height"] == 35
    assert diag["dpi"] == 144 and diag["open_dialogs"] == [] and diag["can_trigger"] is True
    assert diag["tools_icon_point"] == list(fl_windows.scaled_tools_icon_point(600, 35, dpi=144))

    # Windows with open modal dialog blocks automated triggering.
    monkeypatch.setattr(fl_windows, "open_dialogs", lambda: ["Recording"])
    diag_blocked = fl_windows.piano_roll_trigger_diagnostics()
    assert diag_blocked["can_trigger"] is False and diag_blocked["open_dialogs"] == ["Recording"]

    # macOS trusted + frontmost + Piano Roll visible.
    monkeypatch.setattr(fl_windows.sys, "platform", "darwin")
    monkeypatch.setattr(fl_windows, "macos_accessibility_trusted", lambda: True)
    monkeypatch.setattr(fl_windows, "open_dialogs", lambda: [])
    monkeypatch.setattr(fl_windows, "_mac_screen_locked", lambda: False)
    monkeypatch.setattr(fl_windows, "_mac_cg_fl_windows", lambda: [])
    monkeypatch.setattr(
        fl_windows.subprocess,
        "run",
        lambda args, **kw: CompletedProcess(args, 0, "1\n1\n1\nFL Studio\ncom.image-line.flstudio\n", ""),
    )
    mac_diag = fl_windows.piano_roll_trigger_diagnostics()
    json.dumps(mac_diag)
    assert mac_diag["platform"] == "darwin" and mac_diag["accessibility_trusted"] is True
    assert mac_diag["fl_frontmost"] is True and mac_diag["frontmost_app"] == "FL Studio"
    assert mac_diag["fl_window_found"] is True and mac_diag["piano_roll_visible"] is True
    assert mac_diag["can_trigger"] is True

    # macOS without Accessibility permission does not invoke osascript.
    monkeypatch.setattr(fl_windows, "macos_accessibility_trusted", lambda: False)
    calls = []
    monkeypatch.setattr(fl_windows.subprocess, "run", lambda *a, **kw: calls.append(a))
    mac_untrusted = fl_windows.piano_roll_trigger_diagnostics()
    assert calls == [] and mac_untrusted["can_trigger"] is False
    assert "Privacy_Accessibility" in mac_untrusted["hint"]

    # Linux is inert.
    monkeypatch.setattr(fl_windows.sys, "platform", "linux")
    lin_diag = fl_windows.piano_roll_trigger_diagnostics()
    assert lin_diag["platform"] == "linux" and lin_diag["can_trigger"] is False


def test_reload_project_guidance_platforms_and_mru_status(tmp_path, monkeypatch):
    import json
    from fl_studio_mcp import fl_render, flp_transaction

    flp = tmp_path / "MyTrack.flp"
    flp.write_bytes(b"FLhd")
    other = tmp_path / "Other.flp"

    # macOS: direct Apple Event reload.
    monkeypatch.setattr(fl_windows.sys, "platform", "darwin")
    monkeypatch.setattr(fl_render, "fl_instance_count", lambda: 1)
    monkeypatch.setattr(flp_transaction, "recent_flp_paths", lambda: [flp])
    monkeypatch.setattr(fl_windows, "fl_main_window_title", lambda: "MyTrack.flp - FL Studio 2026")
    mac = fl_windows.reload_project_guidance(flp)
    json.dumps(mac)
    assert mac["can_trigger_directly"] is True and mac["requires_manual_recent_files"] is False
    assert mac["method"] == "open_apple_event" and mac["filename"] == "MyTrack.flp"
    assert mac["mru"]["in_mru"] is True and mac["mru"]["position"] == 1 and mac["currently_open"] is True

    # Windows with one FL running: it takes the project itself.
    monkeypatch.setattr(fl_windows.sys, "platform", "win32")
    monkeypatch.setattr(flp_transaction, "recent_flp_paths", lambda: [other, flp])
    monkeypatch.setattr(fl_windows, "fl_main_window_title", lambda: "Other.flp - FL Studio 2026")
    direct = fl_windows.reload_project_guidance(flp)
    assert direct["can_trigger_directly"] is True and direct["requires_manual_recent_files"] is False
    assert direct["method"] == "hand_to_running_fl"
    assert "unsaved changes" in direct["guidance"] and "File > Recent files (item #2" in direct["guidance"]

    # Windows with two FLs running: the user picks the right one. Project in MRU position #2.
    monkeypatch.setattr(fl_render, "fl_instance_count", lambda: 2)
    win_mru = fl_windows.reload_project_guidance(flp)
    assert win_mru["can_trigger_directly"] is False and win_mru["requires_manual_recent_files"] is True
    assert win_mru["method"] == "manual_recent_files"
    assert win_mru["mru"]["in_mru"] is True and win_mru["mru"]["index"] == 1
    assert win_mru["mru"]["position"] == 2 and win_mru["mru"]["is_most_recent"] is False
    assert "File > Recent files" in win_mru["guidance"] and "MyTrack.flp" in win_mru["guidance"]

    # Windows with two FLs running and project NOT in MRU.
    monkeypatch.setattr(flp_transaction, "recent_flp_paths", lambda: [other])
    win_no_mru = fl_windows.reload_project_guidance(flp)
    assert win_no_mru["can_trigger_directly"] is False and win_no_mru["method"] == "manual_file_open"
    assert win_no_mru["mru"]["in_mru"] is False and win_no_mru["mru"]["position"] is None
    assert "MyTrack.flp" in win_no_mru["guidance"]

    # Windows with FL closed and FL64.exe found.
    monkeypatch.setattr(fl_render, "fl_instance_count", lambda: 0)
    monkeypatch.setattr(fl_render, "executable", lambda: tmp_path / "FL64.exe")
    win_closed = fl_windows.reload_project_guidance(flp)
    assert win_closed["can_trigger_directly"] is True and win_closed["method"] == "launch_fl64"
    assert win_closed["requires_manual_recent_files"] is False

    # Linux unsupported.
    monkeypatch.setattr(fl_windows.sys, "platform", "linux")
    lin = fl_windows.reload_project_guidance(flp)
    assert lin["can_trigger_directly"] is False and lin["method"] == "unsupported"


def test_relaunch_fl_project_safely_windows_and_macos(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from fl_studio_mcp import fl_render, flp_transaction

    flp = tmp_path / "MyTrack.flp"
    flp.write_bytes(b"FLhd")
    fake_exe = tmp_path / "FL64.exe"
    fake_exe.write_bytes(b"MZ")

    # macOS delegates directly to reopen_project_in_fl.
    monkeypatch.setattr(fl_windows.sys, "platform", "darwin")
    mac_calls = []
    monkeypatch.setattr(
        fl_windows,
        "reopen_project_in_fl",
        lambda path: mac_calls.append(path) or {"ok": True, "triggered": True, "path": str(path)},
    )
    mac_res = fl_windows.relaunch_fl_project_safely(flp)
    assert mac_res["ok"] is True and mac_calls == [flp.resolve()]

    # Switch to Windows for the 5 safety paths.
    monkeypatch.setattr(fl_windows.sys, "platform", "win32")
    monkeypatch.setattr(flp_transaction, "recent_flp_paths", lambda: [flp])
    monkeypatch.setattr(fl_render, "executable", lambda: fake_exe)

    posted: list[tuple[int, int, int, int]] = []
    popen_calls: list[tuple[list[str], dict]] = []
    run_calls: list[tuple] = []

    class FakeUser32:
        def PostMessageW(self, hwnd, msg, wparam, lparam):
            posted.append((hwnd, msg, wparam, lparam))
            return 1

    monkeypatch.setattr(fl_windows, "_user32", lambda: FakeUser32())
    monkeypatch.setattr(
        fl_windows.subprocess,
        "Popen",
        lambda cmd, **kw: popen_calls.append((list(cmd), kw)) or SimpleNamespace(pid=43210),
    )
    monkeypatch.setattr(fl_windows.subprocess, "run", lambda *a, **kw: run_calls.append((a, kw)))
    monkeypatch.setattr(fl_windows.time, "sleep", lambda _dt: None)

    # Path 1: allow_restart=False (safe default) never closes FL or spawns a duplicate.
    monkeypatch.setattr(fl_render, "fl_instance_count", lambda: 1)
    monkeypatch.setattr(fl_windows, "fl_main_window_title", lambda: "MyTrack.flp - FL Studio 2026")
    res_default = fl_windows.relaunch_fl_project_safely(flp, allow_restart=False)
    assert res_default["ok"] is True
    assert res_default["reloaded"] is False
    assert res_default["manual_reload_required"] is True
    assert res_default["restart_available"] is True
    assert isinstance(res_default["guidance"], dict)
    assert res_default["guidance"]["filename"] == "MyTrack.flp"
    assert posted == [] and popen_calls == []

    # Path 2: Dirty window title (unsaved edits) refuses cleanly without posting WM_CLOSE.
    monkeypatch.setattr(fl_windows, "open_dialogs", lambda: [])
    for dirty_title in (
        "MyTrack.flp - FL Studio 2026*",
        "MyTrack.flp* - FL Studio 2026",
        "MyTrack.flp (unsaved) - FL Studio 2026",
        "MyTrack.flp [modified] - FL Studio 2026",
    ):
        monkeypatch.setattr(fl_windows, "fl_main_window_title", lambda t=dirty_title: t)
        res_dirty = fl_windows.relaunch_fl_project_safely(flp, allow_restart=True)
        assert res_dirty["ok"] is False
        assert res_dirty["error"] == "unsaved_edits_in_fl"
        assert res_dirty["reloaded"] is False
        assert "Save in FL Studio first" in res_dirty["hint"]
    assert posted == [] and popen_calls == []

    # Path 3: Open modal dialog refuses cleanly without posting WM_CLOSE.
    monkeypatch.setattr(fl_windows, "fl_main_window_title", lambda: "MyTrack.flp - FL Studio 2026")
    monkeypatch.setattr(fl_windows, "open_dialogs", lambda: ["Recording"])
    res_dialog = fl_windows.relaunch_fl_project_safely(flp, allow_restart=True)
    assert res_dialog["ok"] is False
    assert res_dialog["error"] == "fl_dialog_open"
    assert res_dialog["reloaded"] is False
    assert res_dialog["open_dialogs"] == ["Recording"]
    assert posted == [] and popen_calls == []

    # Path 4: Close timeout NEVER kills FL and does NOT launch a duplicate.
    clean_flag = lambda: {"ok": True, "changed": False, "flag": 0}  # noqa: E731
    monkeypatch.setattr(fl_windows, "open_dialogs", lambda: [])
    monkeypatch.setattr(fl_windows, "_process_image_path", lambda _pid: None)
    monkeypatch.setattr(fl_windows, "_open_process_sync_handle", lambda _pid: None)
    monkeypatch.setattr(
        fl_windows,
        "_windows",
        lambda _u, parent=None: [(777, fl_windows.MAIN_FORM_CLASS, "MyTrack.flp - FL Studio 2026", 99)],
    )
    monkeypatch.setattr(fl_render, "fl_instance_count", lambda: 1)
    res_timeout = fl_windows.relaunch_fl_project_safely(
        flp,
        allow_restart=True,
        wait_close_sec=0.0,
        changed_flag_fn=clean_flag,
    )
    assert res_timeout["ok"] is False
    assert res_timeout["error"] == "fl_close_timeout"
    assert res_timeout["reloaded"] is False
    assert "did not close" in res_timeout["hint"]
    assert posted == [(777, fl_windows.WM_CLOSE, 0, 0)]
    assert popen_calls == [] and run_calls == []

    # Path 5: Clean close + relaunch success.
    posted.clear()
    win_states = iter([
        [(888, fl_windows.MAIN_FORM_CLASS, "MyTrack.flp - FL Studio 2026", 99)],  # initial enumerate
        [(888, fl_windows.MAIN_FORM_CLASS, "MyTrack.flp - FL Studio 2026", 99)],  # poll 1: still closing
        [],  # poll 2: window closed
    ])
    inst_counts = iter([1, 0])
    monkeypatch.setattr(fl_windows, "_windows", lambda _u, parent=None: next(win_states, []))
    monkeypatch.setattr(fl_render, "fl_instance_count", lambda: next(inst_counts, 0))
    res_ok = fl_windows.relaunch_fl_project_safely(
        flp,
        allow_restart=True,
        fl_exe=fake_exe,
        wait_close_sec=2.0,
        changed_flag_fn=clean_flag,
    )
    assert res_ok == {
        "ok": True,
        "reloaded": True,
        "restarted": True,
        "restart_launched": True,
        "load_confirmed": None,
        "executable": str(fake_exe),
        "project_path": str(flp.resolve()),
        "pid": 43210,
    }
    assert posted == [(888, fl_windows.WM_CLOSE, 0, 0)]
    assert len(popen_calls) == 1
    cmd, kw = popen_calls[0]
    assert cmd == [str(fake_exe), str(flp.resolve())]
    assert kw["creationflags"] & getattr(fl_windows.subprocess, "CREATE_NEW_PROCESS_GROUP", 0) == getattr(
        fl_windows.subprocess, "CREATE_NEW_PROCESS_GROUP", 0
    )
    assert run_calls == []


def test_relaunch_fl_project_safely_hardened_guards_and_confirmation(tmp_path, monkeypatch):
    """WR1-C1 & WR1-H3: Verify multi-instance, #32770 dialog, different project, fail-closed changedFlag,
    pre-close exe verification, FL64 (scaled).exe, PID wait, grace sleep, and relaunch confirmation."""
    from types import SimpleNamespace
    from fl_studio_mcp import fl_render

    target_flp = tmp_path / "Target.flp"
    target_flp.write_bytes(b"FLhd")
    scaled_exe = tmp_path / "FL64 (scaled).exe"
    scaled_exe.write_bytes(b"MZ")

    posted: list[tuple[int, int, int, int]] = []
    popen_calls: list[list[str]] = []
    sleeps: list[float] = []

    class FakeUser32:
        def PostMessageW(self, hwnd, msg, wparam, lparam):
            posted.append((hwnd, msg, wparam, lparam))
            return 1

    monkeypatch.setattr(fl_windows.sys, "platform", "win32")
    monkeypatch.setattr(fl_windows, "_user32", lambda: FakeUser32())
    monkeypatch.setattr(fl_windows, "open_dialogs", lambda: [])
    monkeypatch.setattr(fl_windows, "fl_main_window_title", lambda: "Target.flp - FL Studio 2026")
    monkeypatch.setattr(fl_windows, "_process_image_path", lambda _pid: scaled_exe)
    monkeypatch.setattr(fl_windows, "_open_process_sync_handle", lambda _pid: None)
    monkeypatch.setattr(fl_render, "fl_instance_count", lambda: 1)
    monkeypatch.setattr(fl_render, "executable", lambda: None)
    monkeypatch.setattr(
        fl_windows.subprocess,
        "Popen",
        lambda cmd, **kw: popen_calls.append(list(cmd)) or SimpleNamespace(pid=54321),
    )
    monkeypatch.setattr(fl_windows.time, "sleep", lambda dt: sleeps.append(dt))

    clean = lambda: {"ok": True, "changed": False, "flag": 0}  # noqa: E731

    # 1. Multiple FL instances -> refuse without WM_CLOSE.
    monkeypatch.setattr(
        fl_windows,
        "_windows",
        lambda _u, parent=None: [
            (101, fl_windows.MAIN_FORM_CLASS, "Target.flp - FL Studio 2026", 11),
            (102, fl_windows.MAIN_FORM_CLASS, "Other.flp - FL Studio 2026", 22),
        ],
    )
    r_multi = fl_windows.relaunch_fl_project_safely(target_flp, allow_restart=True, changed_flag_fn=clean)
    assert r_multi["ok"] is False and r_multi["reloaded"] is False
    assert r_multi["error"] == "multiple_fl_instances"
    assert posted == [] and popen_calls == []

    # 2. Win32 #32770 dialog owned by FL PID blocks restart; unrelated PID #32770 does not.
    monkeypatch.setattr(
        fl_windows,
        "_windows",
        lambda _u, parent=None: [
            (101, fl_windows.MAIN_FORM_CLASS, "Target.flp - FL Studio 2026", 11),
            (201, fl_windows.FILE_DIALOG_CLASS, "Save As", 11),
        ],
    )
    r_dlg = fl_windows.relaunch_fl_project_safely(target_flp, allow_restart=True, changed_flag_fn=clean)
    assert r_dlg["ok"] is False and r_dlg["error"] == "fl_dialog_open"
    assert "Save As" in r_dlg["open_dialogs"]
    assert posted == [] and popen_calls == []

    # Helper _fl_blocking_dialogs detects both TMsgForm and #32770 for FL PIDs only.
    assert fl_windows._fl_blocking_dialogs(
        {11},
        windows=[
            (101, fl_windows.MAIN_FORM_CLASS, "Target.flp - FL Studio 2026", 11),
            (201, fl_windows.DIALOG_CLASS, "Confirm", 11),
            (202, fl_windows.FILE_DIALOG_CLASS, "Open", 11),
            (203, fl_windows.FILE_DIALOG_CLASS, "Notepad Save", 999),
        ],
    ) == ["Confirm", "Open"]

    # 3. Different project open -> refuse with different_project_open without WM_CLOSE.
    monkeypatch.setattr(
        fl_windows,
        "_windows",
        lambda _u, parent=None: [(101, fl_windows.MAIN_FORM_CLASS, "OtherSong.flp - FL Studio 2026", 11)],
    )
    monkeypatch.setattr(fl_windows, "fl_main_window_title", lambda: "OtherSong.flp - FL Studio 2026")
    r_diff = fl_windows.relaunch_fl_project_safely(target_flp, allow_restart=True, changed_flag_fn=clean)
    assert r_diff["ok"] is False and r_diff["error"] == "different_project_open"
    assert posted == [] and popen_calls == []

    # 4. Authoritative changed_flag_fn reports dirty even when title lacks '*' -> refuse.
    monkeypatch.setattr(
        fl_windows,
        "_windows",
        lambda _u, parent=None: [(101, fl_windows.MAIN_FORM_CLASS, "Target.flp - FL Studio 2026", 11)],
    )
    monkeypatch.setattr(fl_windows, "fl_main_window_title", lambda: "Target.flp - FL Studio 2026")
    r_dirty_flag = fl_windows.relaunch_fl_project_safely(
        target_flp,
        allow_restart=True,
        changed_flag_fn=lambda: {"ok": True, "changed": True, "flag": 1},
    )
    assert r_dirty_flag["ok"] is False and r_dirty_flag["error"] == "unsaved_edits_in_fl"
    assert posted == [] and popen_calls == []

    # 5. Bridge unavailable / raises / returns ok=False -> fail CLOSED with cannot_verify_clean_state!
    def _boom():
        raise RuntimeError("bridge offline")

    for bad_fn in (_boom, lambda: {"ok": False, "error": "unsupported"}, lambda: None):
        r_unver = fl_windows.relaunch_fl_project_safely(
            target_flp,
            allow_restart=True,
            changed_flag_fn=bad_fn,
        )
        assert r_unver["ok"] is False and r_unver["error"] == "cannot_verify_clean_state"
    assert posted == [] and popen_calls == []

    # 6. Invalid / missing executable is refused BEFORE posting WM_CLOSE.
    monkeypatch.setattr(fl_windows, "_process_image_path", lambda _pid: None)
    r_no_exe = fl_windows.relaunch_fl_project_safely(
        target_flp,
        allow_restart=True,
        fl_exe=tmp_path / "MissingFL64.exe",
        changed_flag_fn=clean,
    )
    assert r_no_exe["ok"] is False and r_no_exe["error"] == "fl_executable_not_found"
    assert posted == [] and popen_calls == []

    # 7. Running FL64 (scaled).exe + PID handle exit + post_close_grace_sec + confirmed relaunch.
    monkeypatch.setattr(fl_windows, "_process_image_path", lambda _pid: scaled_exe)
    monkeypatch.setattr(fl_windows, "_wait_process_exit", lambda pid, timeout, sync_handle=None: True)
    titles = iter([
        "Target.flp - FL Studio 2026",  # pre-close check
        None,                           # relaunch poll 1: still starting
        "Target.flp - FL Studio 2026",  # relaunch poll 2: confirmed!
    ])
    monkeypatch.setattr(fl_windows, "fl_main_window_title", lambda: next(titles, "Target.flp - FL Studio 2026"))
    sleeps.clear()
    r_confirmed = fl_windows.relaunch_fl_project_safely(
        target_flp,
        allow_restart=True,
        post_close_grace_sec=2.0,
        confirm_relaunch_sec=2.0,
        changed_flag_fn=clean,
    )
    assert r_confirmed["ok"] is True
    assert r_confirmed["reloaded"] is True
    assert r_confirmed["restarted"] is True
    assert r_confirmed["load_confirmed"] is True
    assert r_confirmed["executable"] == str(scaled_exe)
    assert posted == [(101, fl_windows.WM_CLOSE, 0, 0)]
    assert popen_calls[-1] == [str(scaled_exe), str(target_flp.resolve())]
    assert 2.0 in sleeps

    # 8. Unconfirmed relaunch (timeout) -> ok=True, reloaded=False, load_confirmed=False.
    posted.clear()
    popen_calls.clear()
    clock = [100.0]

    def _adv_sleep(dt: float) -> None:
        clock[0] += dt

    monkeypatch.setattr(fl_windows.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(fl_windows.time, "sleep", _adv_sleep)
    relaunch_titles = iter(["Target.flp - FL Studio 2026", None, None, None])
    monkeypatch.setattr(fl_windows, "fl_main_window_title", lambda: next(relaunch_titles, None))
    r_unconf = fl_windows.relaunch_fl_project_safely(
        target_flp,
        allow_restart=True,
        post_close_grace_sec=0.0,
        confirm_relaunch_sec=0.5,
        changed_flag_fn=clean,
    )
    assert r_unconf["ok"] is True
    assert r_unconf["reloaded"] is False
    assert r_unconf["restart_launched"] is True
    assert r_unconf["load_confirmed"] is False
    assert len(popen_calls) == 1


def test_fl_render_running_includes_live_alternative(tmp_path, monkeypatch):
    from pathlib import Path
    from fl_studio_mcp import fl_render

    flp = tmp_path / "Track.flp"
    flp.write_bytes(b"FLhd")
    monkeypatch.setattr(fl_render, "executable", lambda: Path("FL64.exe"))
    monkeypatch.setattr(fl_render, "fl_instance_count", lambda: 1)
    monkeypatch.setattr(fl_render, "_WAIT_POLL_SEC", 0.01)

    immediate = fl_render.render(flp)
    assert immediate["ok"] is False
    assert immediate["error"] == "FL Studio is already running"
    assert immediate["live_alternative"]["tool"] == "mixer_bounce_stems"
    assert "mixer_listen" in immediate["live_alternative"]["hint"]

    timed_out = fl_render.render(flp, wait_for_fl_close_sec=0.03)
    assert timed_out["ok"] is False
    assert timed_out["error"] == "FL Studio is still running"
    assert "waited_for_fl_sec" in timed_out and "hint" in timed_out
    assert timed_out["live_alternative"]["tool"] == "mixer_bounce_stems"
    assert "mixer_listen" in timed_out["live_alternative"]["hint"]


def test_mac_coregraphics_window_dialog_title_and_welcome_fallback(monkeypatch):
    """Issue #17 live Mac Mini finding: OsxFL (MacVclCocoa_x64) exposes 0 AXWindows to System Events,
    so CoreGraphics CGWindowList augments main title, modal dialogs, diagnostics, and startup modals."""
    from subprocess import CompletedProcess

    monkeypatch.setattr(fl_windows.sys, "platform", "darwin")
    monkeypatch.setattr(fl_windows, "macos_accessibility_trusted", lambda: True)
    # System Events reports 0 windows for OsxFL (exact real FL 26.2.1 macOS behavior).
    monkeypatch.setattr(
        fl_windows.subprocess,
        "run",
        lambda args, **kw: CompletedProcess(args, 0, "0\n0\n0\n\n\n" if "frontmost is true" in args[2] else "", ""),
    )
    monkeypatch.setattr(fl_windows, "_mac_screen_locked", lambda: False)
    monkeypatch.setattr(
        fl_windows,
        "_mac_cg_fl_windows",
        lambda: [
            {"pid": 123, "owner": "OsxFL", "name": "Confirm", "layer": 0, "width": 344.0, "height": 208.0},
            {"pid": 123, "owner": "OsxFL", "name": "MyTrack.flp - FL Studio 2026", "layer": 0, "width": 1882.0, "height": 947.0},
        ],
    )

    assert fl_windows.fl_main_window_title() == "MyTrack.flp - FL Studio 2026"
    assert fl_windows.open_dialogs() == ["Confirm"]
    diag = fl_windows.piano_roll_trigger_diagnostics()
    assert diag["fl_window_found"] is True
    assert diag["open_dialogs"] == ["Confirm"]
    assert diag["screen_locked"] is False
    assert diag["can_trigger"] is False
    assert fl_windows.fl_welcome_wizard_open() is False

    # Screen locked reports screen_locked=True with an actionable hint.
    monkeypatch.setattr(fl_windows, "_mac_screen_locked", lambda: True)
    locked_diag = fl_windows.piano_roll_trigger_diagnostics()
    assert locked_diag["screen_locked"] is True
    assert "locked" in locked_diag.get("hint", "").lower()

    # Centered untitled startup modal (858x563) before main frame appears -> fl_welcome_wizard_open() is True.
    monkeypatch.setattr(
        fl_windows,
        "_mac_cg_fl_windows",
        lambda: [{"pid": 123, "owner": "OsxFL", "name": "", "layer": 0, "width": 858.0, "height": 563.0}],
    )
    assert fl_windows.fl_welcome_wizard_open() is True

    # Real FL 26.2.1 macOS startup layout: untitled 858x563 modal in front of 1882x947 main frame.
    # Detected when bridge_offline=True (doctor), without false-positiving when bridge is live.
    monkeypatch.setattr(
        fl_windows,
        "_mac_cg_fl_windows",
        lambda: [
            {"pid": 123, "owner": "FL Studio", "name": "", "layer": 0, "width": 858.0, "height": 563.0},
            {"pid": 123, "owner": "FL Studio", "name": "FL Studio 2026", "layer": 0, "width": 1882.0, "height": 947.0},
        ],
    )
    assert fl_windows.fl_welcome_wizard_open() is False
    assert fl_windows.fl_welcome_wizard_open(bridge_offline=True) is True


def test_message_boxes_of_one_process_are_closed(monkeypatch):
    monkeypatch.setattr(fl_windows.sys, "platform", "win32")  # macOS lists its dialogs another way
    posted = []

    class User32:
        def PostMessageW(self, hwnd, msg, wparam, lparam):
            posted.append((hwnd, msg))

    monkeypatch.setattr(fl_windows, "_user32", User32)
    monkeypatch.setattr(fl_windows, "_windows", lambda _u, parent=None: [
        (1, fl_windows.MAIN_FORM_CLASS, "Song - FL Studio 2026", 11),
        (2, "TMsgForm", "Error", 11),
        (3, "TFLMsgForm", "Warning", 11),
        (4, "TMsgForm", "Error", 22),
        (5, fl_windows.MAIN_FORM_CLASS, "FL Studio 2026", 22),
    ])
    assert fl_windows.open_dialogs() == ["Error", "Warning", "Error"]
    assert fl_windows.close_message_boxes(11) == ["Error", "Warning"]
    assert posted == [(2, fl_windows.WM_CLOSE), (3, fl_windows.WM_CLOSE)]
    monkeypatch.setattr(fl_windows, "_user32", lambda: None)
    assert fl_windows.close_message_boxes(11) == []


def test_close_message_boxes_rejects_invalid_pids(monkeypatch):
    posted = []

    class User32:
        def PostMessageW(self, hwnd, msg, wparam, lparam):
            posted.append((hwnd, msg))

    monkeypatch.setattr(fl_windows, "_user32", User32)
    monkeypatch.setattr(fl_windows, "_windows", lambda _u, parent=None: [
        (1, "TMsgForm", "Stray", 0),
    ])
    for bad_pid in (0, -1, False):
        assert fl_windows.close_message_boxes(bad_pid) == []
    assert posted == []


def test_relaunch_fl_project_safely_matches_song_title(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from fl_studio_mcp import fl_render

    name = ("Night Drive\0").encode("utf-16le")
    body = bytes([199, 12]) + b"26.2.3.5893\0" + bytes([194, len(name)]) + name
    flp = tmp_path / "beat_v7.flp"
    flp.write_bytes(
        b"FLhd" + (6).to_bytes(4, "little") + bytes([0, 0, 1, 0, 96, 0])
        + b"FLdt" + len(body).to_bytes(4, "little") + body
    )
    fake_exe = tmp_path / "FL64.exe"
    fake_exe.write_bytes(b"MZ")

    posted: list[tuple[int, int, int, int]] = []
    popen_calls: list[list[str]] = []

    class FakeUser32:
        def PostMessageW(self, hwnd, msg, wparam, lparam):
            posted.append((hwnd, msg, wparam, lparam))
            return 1

    monkeypatch.setattr(fl_windows.sys, "platform", "win32")
    monkeypatch.setattr(fl_windows, "_user32", lambda: FakeUser32())
    monkeypatch.setattr(fl_windows, "open_dialogs", lambda: [])
    monkeypatch.setattr(fl_windows, "_process_image_path", lambda _pid: fake_exe)
    monkeypatch.setattr(fl_windows, "_open_process_sync_handle", lambda _pid: None)
    monkeypatch.setattr(fl_windows, "_wait_process_exit", lambda pid, timeout, sync_handle=None: True)
    monkeypatch.setattr(fl_render, "fl_instance_count", lambda: 1)
    monkeypatch.setattr(
        fl_windows,
        "_windows",
        lambda _u, parent=None: [(101, fl_windows.MAIN_FORM_CLASS, "Night Drive - FL Studio 2026", 11)],
    )
    monkeypatch.setattr(
        fl_windows.subprocess,
        "Popen",
        lambda cmd, **kw: popen_calls.append(list(cmd)) or SimpleNamespace(pid=54321),
    )
    monkeypatch.setattr(fl_windows.time, "sleep", lambda _dt: None)

    clean = lambda: {"ok": True, "changed": False, "flag": 0}  # noqa: E731

    # Window title naming a different `.flp` file (even with the same text as song title) is still refused.
    monkeypatch.setattr(fl_windows, "fl_main_window_title", lambda: "Night Drive.flp - FL Studio 2026")
    refused = fl_windows.relaunch_fl_project_safely(flp, allow_restart=True, changed_flag_fn=clean)
    assert refused["ok"] is False and refused["error"] == "different_project_open"
    assert posted == [] and popen_calls == []

    # Song title without `.flp` passes the pre-close guard AND confirms relaunch open!
    titles = iter(["Night Drive - FL Studio 2026", None, "Night Drive - FL Studio 2026"])
    monkeypatch.setattr(fl_windows, "fl_main_window_title", lambda: next(titles, "Night Drive - FL Studio 2026"))
    res = fl_windows.relaunch_fl_project_safely(
        flp,
        allow_restart=True,
        post_close_grace_sec=0.0,
        confirm_relaunch_sec=1.0,
        changed_flag_fn=clean,
    )
    assert res["ok"] is True and res["reloaded"] is True and res["load_confirmed"] is True
    assert posted == [(101, fl_windows.WM_CLOSE, 0, 0)]
    assert popen_calls == [[str(fake_exe), str(flp.resolve())]]
