import io
import sys

import numpy as np
import pytest

from harness.human_ui import parse_key_byte, render_ansi_frame, render_screen, terminal_human_query
from harness.schemas import MonitorStatus


def test_render_ansi_frame_produces_half_block_lines_with_color_codes():
    frame = np.zeros((60, 80, 3), dtype=np.uint8)
    frame[..., 0] = 200
    lines = render_ansi_frame(frame, cols=40)
    assert len(lines) == 15  # 40 * (60/80) / 2
    assert all("▀" in ln for ln in lines)
    assert "\x1b[38;2;200;0;0m" in lines[0]


def test_render_ansi_frame_rejects_non_rgb():
    with pytest.raises(ValueError):
        render_ansi_frame(np.zeros((4, 4), dtype=np.uint8))


def test_parse_key_byte_mapping():
    assert parse_key_byte(b" ") is MonitorStatus.CONTINUE
    assert parse_key_byte(b"\r") is MonitorStatus.COMPLETE
    assert parse_key_byte(b"\n") is MonitorStatus.COMPLETE
    assert parse_key_byte(b"u") is MonitorStatus.UNKNOWN
    assert parse_key_byte(b"U") is MonitorStatus.UNKNOWN
    assert parse_key_byte(b"x") is None
    assert parse_key_byte(b"") is None


def test_render_screen_shows_conditions_and_view_names():
    frames = {"head_camera": np.zeros((240, 320, 3), dtype=np.uint8)}
    screen = render_screen(frames, "gripper around the cup rim", "cup tipped over")
    assert "gripper around the cup rim" in screen
    assert "cup tipped over" in screen
    assert "head_camera (320x240)" in screen
    assert "[Space] Continue" in screen and "[Enter] Complete" in screen and "[Esc] Abort" in screen and "Unknown" in screen


def test_terminal_human_query_requires_a_tty(monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("x"))
    with pytest.raises(RuntimeError):
        terminal_human_query({"head": np.zeros((4, 4, 3), dtype=np.uint8)}, "cond")
