import pytest

from harness.gui_monitor import CAMERAS, _BUTTONS, _KEY_BINDINGS, HumanFeedbackWindow
from harness.schemas import MonitorStatus


def test_camera_layout_and_controls_match_robotwin_monitor():
    assert [k for k, _ in CAMERAS] == ["head_camera", "left_camera", "right_camera"]
    assert {s for s, _t, _b, _a in _BUTTONS} == set(MonitorStatus)
    bindings = dict(_KEY_BINDINGS)
    assert bindings["<space>"] is MonitorStatus.CONTINUE
    assert bindings["<Return>"] is MonitorStatus.COMPLETE
    assert bindings["<Escape>"] is MonitorStatus.ABORT
    assert bindings["<u>"] is MonitorStatus.UNKNOWN


class _TTY:
    def isatty(self):
        return True


class _NoTTY:
    def isatty(self):
        return False


def _blank_window():
    w = HumanFeedbackWindow.__new__(HumanFeedbackWindow)
    w.alive = False
    w.root = None
    w._init_error = RuntimeError("no display")
    return w


def test_unavailable_window_falls_back_to_terminal_when_tty(monkeypatch):
    w = _blank_window()
    monkeypatch.setattr("harness.gui_monitor.sys.stdin", _TTY())
    seen = {}

    def fake_terminal(frames, until_cond, abort_cond):
        seen["u"] = until_cond
        seen["a"] = abort_cond
        return MonitorStatus.CONTINUE

    monkeypatch.setattr("harness.human_ui.terminal_human_query", fake_terminal)
    assert w.wait_for_decision({}, "cond-u", "cond-a") is MonitorStatus.CONTINUE
    assert seen == {"u": "cond-u", "a": "cond-a"}


def test_unavailable_window_without_tty_raises(monkeypatch):
    w = _blank_window()
    monkeypatch.setattr("harness.gui_monitor.sys.stdin", _NoTTY())
    with pytest.raises(RuntimeError):
        w.wait_for_decision({}, "u", None)


def test_blank_window_cannot_start():
    assert _blank_window().wait_for_start() is False


def test_nonblocking_defaults_are_continue():
    # the non-blocking contract is encoded in the constructor defaults:
    # decision_timeout_s defaults to one sample interval, default verdict is CONTINUE
    import inspect

    from harness.schemas import MonitorStatus as MS

    sig = inspect.signature(HumanFeedbackWindow.__init__)
    assert sig.parameters["decision_timeout_s"].default == 0.25
    assert sig.parameters["default_status"].default is MS.CONTINUE
