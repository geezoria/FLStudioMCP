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
