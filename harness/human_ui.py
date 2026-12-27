"""Terminal (TTY) keyboard feedback UI for HumanMonitor.

Renders the monitor-visible camera frame(s) as 24-bit ANSI half-block art, shows the condition text,
and waits for a single keypress:
    Space = Continue   Enter = Complete   Esc = Abort   u = Unknown
Requires an interactive terminal (run inside a normal terminal / tmux / `ssh -t`). No X/GUI dependency.
"""
from __future__ import annotations

import os
import sys
from typing import Optional

import numpy as np
from PIL import Image

from .schemas import MonitorStatus


def render_ansi_frame(frame: np.ndarray, cols: int = 64) -> list[str]:
    """Downsample an RGB frame and render it as colored half-block (▀) terminal lines."""
    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError("frame must be HxWx3 RGB")
    h, w = arr.shape[:2]
    rows = max(4, int(round(cols * (h / max(w, 1)) / 2.0)))
    img = Image.fromarray(arr[:, :, :3].astype(np.uint8)).resize((cols, rows * 2), Image.BILINEAR)
    pix = np.asarray(img)
    lines: list[str] = []
    for r in range(rows):
        top = pix[2 * r]
        bot = pix[2 * r + 1]
        parts: list[str] = []
        for c in range(cols):
            tr, tg, tb = int(top[c][0]), int(top[c][1]), int(top[c][2])
            br, bg, bb = int(bot[c][0]), int(bot[c][1]), int(bot[c][2])
            parts.append(f"\x1b[38;2;{tr};{tg};{tb}m\x1b[48;2;{br};{bg};{bb}m▀")
        lines.append("".join(parts) + "\x1b[0m")
    return lines


def parse_key_byte(ch: bytes) -> Optional[MonitorStatus]:
    """Map a single raw key byte to a monitor status (ESC is handled separately for escape sequences)."""
    if not ch:
        return None
    b = ch[:1]
    if b == b" ":
        return MonitorStatus.CONTINUE
    if b in (b"\r", b"\n"):
        return MonitorStatus.COMPLETE
    if b in (b"u", b"U"):
        return MonitorStatus.UNKNOWN
    return None


def render_screen(frames: dict, until_cond: str = "", abort_cond: Optional[str] = None) -> str:
    try:
        term_w, term_h = os.get_terminal_size(sys.stdout.fileno())
    except Exception:
        term_w, term_h = 80, 24
    first = next(iter(frames.values()), None)
    if first is not None:
        fh, fw = np.asarray(first).shape[:2]
        max_img_rows = max(6, term_h - 10)
        cols = min(56, term_w - 1, int(max_img_rows * 2 * fw / max(fh, 1)))
    else:
        cols = min(56, term_w - 1)
    cols = max(24, cols)
    lines = [
        "\x1b[2J\x1b[H",
        "=== Human monitor — keyboard feedback ===",
        f"until:    {until_cond or '-'}",
        f"abort_if: {abort_cond or '-'}",
    ]
    for name, frame in frames.items():
        f = np.asarray(frame)
        lines.append(f"--- view: {name} ({f.shape[1]}x{f.shape[0]}) ---")
        lines.extend(render_ansi_frame(f, cols=cols))
    lines.append("")
    lines.append("Keys: [Space] Continue   [Enter] Complete")
    lines.append("      [Esc] Abort      [u] Unknown   (Ctrl-C quit)")
    lines.append("> ")
    return "\n".join(lines)


def terminal_human_query(frames: dict, until_cond: str = "", abort_cond: Optional[str] = None) -> MonitorStatus:
    """Show the current monitor frame and block until the human presses one of the 4 keys."""
    if not sys.stdin.isatty():
        raise RuntimeError(
            "HumanMonitor terminal UI needs an interactive TTY; run the command in a terminal / tmux / `ssh -t`."
        )
    import os
    import select
    import termios
    import tty
    fd = sys.stdin.fileno()
    screen = render_screen(frames, until_cond, abort_cond)
    old = termios.tcgetattr(fd)
    try:
        # cbreak (not raw): single-key reads without echo, but keeps output post-processing (ONLCR) so
        # newlines return to column 0 and the ANSI frame lays out correctly.
        tty.setcbreak(fd)
        sys.stdout.write("\x1b[?25l" + screen)
        sys.stdout.flush()
        while True:
            b = os.read(fd, 1)
            if not b:
                raise RuntimeError("stdin closed while waiting for human feedback")
            if b == b"\x03":
                raise KeyboardInterrupt
            if b == b"\x1b":
                # lone ESC = Abort; ESC followed by more bytes is an escape sequence (arrow keys, etc.) -> ignore
                ready, _, _ = select.select([fd], [], [], 0.06)
                if ready:
                    while True:
                        more, _, _ = select.select([fd], [], [], 0.01)
                        if not more:
                            break
                        os.read(fd, 8)
                    continue
                return MonitorStatus.ABORT
            status = parse_key_byte(b)
            if status is not None:
                return status
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        sys.stdout.write("\x1b[?25h\x1b[2J\x1b[H")
        sys.stdout.flush()
