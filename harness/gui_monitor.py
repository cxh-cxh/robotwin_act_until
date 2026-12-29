"""Standalone Tkinter window merging RoboTwin's live 3-camera monitor with human keyboard feedback.

Layout
  left column  : HEAD CAMERA / LEFT WRIST / RIGHT WRIST (same 3-camera view as envs/utils/camera_monitor.py)
  right column : current monitor conditions (until / abort_if), verdict status, 4 buttons + key bindings
                 Space=Continue, Enter=Complete, Esc=Abort, U=Unknown

Drop-in replacement for RoboTwin's CameraMonitor: implements `.alive`, `.update(frames)`, `.close()` so the
task env can set `env._camera_monitor = HumanFeedbackWindow(...)`. `wait_for_decision(...)` is used as
HumanMonitor's input_fn.
"""
from __future__ import annotations

import sys
import time
from typing import Any, Callable, Optional

import numpy as np

from .schemas import MonitorStatus

CAMERAS = (
    ("head_camera", "HEAD CAMERA"),
    ("left_camera", "LEFT WRIST"),
    ("right_camera", "RIGHT WRIST"),
)

_BG = "#101010"
_VISIBLE_FG = "#33ff99"
_HIDDEN_FG = "#6f7378"
_STATUS_COLORS = {
    MonitorStatus.CONTINUE: "#8fd3ff",
    MonitorStatus.COMPLETE: "#33ff99",
    MonitorStatus.ABORT: "#ff6b6b",
    MonitorStatus.UNKNOWN: "#c9c9c9",
}
_BUTTONS = (
    (MonitorStatus.CONTINUE, "Space · Continue", "#2e7d32", "#1b5e20"),
    (MonitorStatus.COMPLETE, "Enter · Complete", "#1565c0", "#0d47a1"),
    (MonitorStatus.ABORT, "Esc · Abort", "#b71c1c", "#7f0000"),
    (MonitorStatus.UNKNOWN, "U · Unknown", "#555555", "#333333"),
)
_KEY_BINDINGS = (
    ("<space>", MonitorStatus.CONTINUE),
    ("<Return>", MonitorStatus.COMPLETE),
    ("<KP_Enter>", MonitorStatus.COMPLETE),
    ("<Escape>", MonitorStatus.ABORT),
    ("<u>", MonitorStatus.UNKNOWN),
    ("<U>", MonitorStatus.UNKNOWN),
)


class HumanFeedbackWindow:
    """Merged 3-camera + human feedback window backed by Tkinter."""

    def __init__(
        self,
        visible_cameras: Optional[list[str]] = None,
        latency_ms: Optional[float] = None,
        title: str = "RoboTwin Human Monitor (3-camera + keyboard feedback)",
        decision_timeout_s: float = 0.25,
        default_status: MonitorStatus = MonitorStatus.CONTINUE,
    ):
        self.visible = set(visible_cameras if visible_cameras is not None else (key for key, _ in CAMERAS))
        self.latency_ms = latency_ms
        self.title = title
        # Non-blocking human monitor: wait at most one sample interval for a key/click, else default_status.
        self.decision_timeout_s = max(0.0, float(decision_timeout_s))
        self.default_status = default_status
        self.alive = False
        self._decision: Optional[MonitorStatus] = None
        self._pending: Optional[MonitorStatus] = None
        self._waiting = False
        self._photos: dict[str, Any] = {}
        self._black_photo = None
        self._init_error: Optional[BaseException] = None
        try:
            import tkinter as tk
            from PIL import Image, ImageTk

            self._tk = tk
            self._Image = Image
            self._ImageTk = ImageTk
            self.root = tk.Tk()
        except Exception as exc:  # no display / missing Tk
            self._init_error = exc
            self.root = None
            return
        try:
            self._build_ui()
            self.alive = True
        except Exception as exc:
            self._init_error = exc
            self.alive = False
            try:
                self.root.destroy()
            except Exception:
                pass

    # ------------------------------------------------------------------ UI construction

    def _build_ui(self) -> None:
        tk = self._tk
        root = self.root
        root.title(self.title)
        root.configure(bg=_BG)
        try:
            root.attributes("-topmost", True)
        except Exception:
            pass
        root.resizable(False, False)
        outer = tk.Frame(root, bg=_BG)
        outer.pack(padx=6, pady=6)

        # ---- left column: the 3 cameras (same order/labels as RoboTwin's CameraMonitor) ----
        cam_col = tk.Frame(outer, bg=_BG)
        cam_col.pack(side=tk.LEFT, anchor="n")
        self.labels: dict[str, Any] = {}
        photo = self._placeholder()
        for key, heading in CAMERAS:
            frame = tk.Frame(cam_col, bg=_BG)
            frame.pack(side=tk.TOP, pady=2)
            is_visible = key in self.visible
            title_text = heading + ("   ● monitor view" if is_visible else "   (not visible to monitor)")
            tk.Label(
                frame,
                text=title_text,
                fg=_VISIBLE_FG if is_visible else _HIDDEN_FG,
                bg=_BG,
                font=("DejaVu Sans", 10, "bold"),
                anchor="w",
            ).pack(fill=tk.X)
            lbl = tk.Label(frame, image=photo, bg="black", bd=1, relief=tk.SOLID)
            lbl.pack()
            lbl.image = photo
            self.labels[key] = lbl
            self._photos[key] = photo

        # ---- right column: human feedback panel ----
        panel = tk.Frame(outer, bg=_BG, width=380)
        panel.pack(side=tk.LEFT, anchor="n", padx=(10, 0))
        panel.pack_propagate(False)
        panel.configure(height=max(700, root.winfo_reqheight()))

        tk.Label(panel, text="HUMAN MONITOR", fg="#ffd54a", bg=_BG, font=("DejaVu Sans", 14, "bold"), anchor="w").pack(
            fill=tk.X, pady=(2, 8)
        )
        self.query_label = tk.Label(
            panel, text="waiting for the next monitor query...", fg="#dddddd", bg=_BG,
            font=("DejaVu Sans", 10), anchor="w", justify="left", wraplength=360,
        )
        self.query_label.pack(fill=tk.X, pady=(0, 8))
        tk.Label(panel, text="until:", fg="#8fd3a8", bg=_BG, font=("DejaVu Sans", 10, "bold"), anchor="w").pack(fill=tk.X)
        self.until_label = tk.Label(
            panel, text="—", fg="#e8f5e9", bg=_BG, font=("DejaVu Sans", 12),
            anchor="w", justify="left", wraplength=360,
        )
        self.until_label.pack(fill=tk.X, pady=(0, 8))
        tk.Label(panel, text="abort_if:", fg="#e0a0a0", bg=_BG, font=("DejaVu Sans", 10, "bold"), anchor="w").pack(fill=tk.X)
        self.abort_label = tk.Label(
            panel, text="—", fg="#ffe3e3", bg=_BG, font=("DejaVu Sans", 12),
            anchor="w", justify="left", wraplength=360,
        )
        self.abort_label.pack(fill=tk.X, pady=(0, 12))
        self.status_label = tk.Label(
            panel, text="status: idle", fg="#bbbbbb", bg=_BG, font=("DejaVu Sans", 12, "bold"),
            anchor="w", justify="left", wraplength=360,
        )
        self.status_label.pack(fill=tk.X, pady=(0, 10))

        btn_frame = tk.Frame(panel, bg=_BG)
        btn_frame.pack(fill=tk.X, pady=(0, 10))
        for i in range(2):
            btn_frame.grid_columnconfigure(i, weight=1)
        self.buttons: dict[MonitorStatus, Any] = {}
        for idx, (status, text, bg, active_bg) in enumerate(_BUTTONS):
            btn = tk.Button(
                btn_frame,
                text=text,
                command=lambda s=status: self._pick(s),
                bg=bg,
                fg="white",
                activebackground=active_bg,
                activeforeground="white",
                font=("DejaVu Sans", 11, "bold"),
                relief=tk.RAISED,
                bd=2,
                padx=8,
                pady=10,
                takefocus=0,
            )
            btn.grid(row=idx // 2, column=idx % 2, sticky="ew", padx=3, pady=3)
            self.buttons[status] = btn

        self.visible_label = tk.Label(
            panel,
            text="monitor can see: " + ", ".join(sorted(self.visible)),
            fg="#88aabb", bg=_BG, font=("DejaVu Sans", 10), anchor="w", justify="left", wraplength=360,
        )
        self.visible_label.pack(fill=tk.X, pady=(4, 2))
        if self.latency_ms is not None:
            tk.Label(
                panel,
                text=f"virtual latency: {self.latency_ms:.0f} ms  (your verdict stops the robot after this delay)",
                fg="#88aabb", bg=_BG, font=("DejaVu Sans", 10), anchor="w", justify="left", wraplength=360,
            ).pack(fill=tk.X, pady=(0, 2))
        tk.Label(
            panel,
            text=(
                f"non-blocking: no input for {self.decision_timeout_s * 1000:.0f} ms "
                f"-> auto {self.default_status.value.title()}"
            ),
            fg="#88aabb", bg=_BG, font=("DejaVu Sans", 10), anchor="w", justify="left", wraplength=360,
        ).pack(fill=tk.X, pady=(0, 2))
        tk.Label(
            panel,
            text="Keys: Space=Continue  Enter=Complete  Esc=Abort  U=Unknown   (or click the buttons)",
            fg="#777777", bg=_BG, font=("DejaVu Sans", 9), anchor="w", justify="left", wraplength=360,
        ).pack(fill=tk.X, pady=(2, 0))

        for seq, status in _KEY_BINDINGS:
            root.bind_all(seq, lambda _e, s=status: self._on_key(s))

        root.protocol("WM_DELETE_WINDOW", self._on_close)
        root.update_idletasks()
        w, h = root.winfo_reqwidth(), root.winfo_reqheight()
        root.geometry(f"{w}x{h}+8+45")
        try:
            root.update()
        except Exception:
            self.alive = False

    # ------------------------------------------------------------------ event handlers

    def _on_key(self, status: MonitorStatus) -> str:
        self._pick(status)
        return "break"

    def _pick(self, status: MonitorStatus) -> None:
        if not self.alive:
            return
        if self._waiting and self._decision is None:
            self._decision = status
        elif not self._waiting:
            # latch a key/click that arrived between two monitor queries for the next query
            self._pending = status
            try:
                self.status_label.configure(
                    text=f"latched: {status.value.upper()} (will apply to the next monitor query)",
                    fg=_STATUS_COLORS.get(status, "#dddddd"),
                )
                self.root.update_idletasks()
                self.root.update()
            except Exception:
                pass

    def _on_close(self) -> None:
        if self._waiting and self._decision is None:
            self._decision = MonitorStatus.ABORT
        self.alive = False
        try:
            self.root.destroy()
        except Exception:
            pass

    # ------------------------------------------------------------------ RoboTwin CameraMonitor-compatible API

    def _placeholder(self):
        if self._black_photo is None:
            self._black_photo = self._ImageTk.PhotoImage(image=self._Image.new("RGB", (320, 240)))
        return self._black_photo

    def update(self, frames: dict[str, np.ndarray]) -> None:
        """Called by the task env on every render with {'head_camera': rgb, 'left_camera': rgb, ...}."""
        if not self.alive or self.root is None:
            return
        try:
            for key, _ in CAMERAS:
                rgb = frames.get(key) if key in self.visible else None
                if rgb is None:
                    photo = self._placeholder()
                else:
                    arr = np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8)[:, :, :3])
                    photo = self._ImageTk.PhotoImage(image=self._Image.fromarray(arr))
                if self._photos.get(key) is photo:
                    continue
                lbl = self.labels[key]
                lbl.configure(image=photo)
                lbl.image = photo
                self._photos[key] = photo
            self.root.update_idletasks()
            self.root.update()
        except self._tk.TclError:
            self.alive = False
        except Exception as exc:  # pragma: no cover - defensive
            print(f"[human_monitor] update error: {exc}")

    # ------------------------------------------------------------------ HumanMonitor input_fn

    def clear_pending(self) -> None:
        """Flush queued GUI events before dropping all input from the previous phase."""
        if self.alive and self.root is not None:
            try:
                self.root.update()
            except self._tk.TclError:
                self.alive = False
        self._pending = None

    def wait_for_decision(
        self,
        frames: Optional[dict[str, np.ndarray]] = None,
        until_cond: str = "",
        abort_cond: Optional[str] = None,
        *,
        timeout_s: Optional[float] = None,
        default_status: Optional[MonitorStatus] = None,
    ) -> MonitorStatus:
        """Non-blocking human verdict: wait at most decision_timeout_s, then return default_status (Continue).

        A keypress / button click during the window is returned immediately; one that arrived between two
        monitor queries is latched and applied to the next query. Closing the window counts as Abort.
        """
        if not self.alive or self.root is None:
            detail = f" ({self._init_error!r})" if self._init_error else ""
            from .human_ui import terminal_human_query

            if sys.stdin.isatty():  # pragma: no cover - terminal fallback
                return terminal_human_query(frames or {}, until_cond, abort_cond)
            raise RuntimeError(f"HumanFeedbackWindow is not available{detail}; no DISPLAY/Tk and no interactive TTY")
        tk = self._tk
        timeout_s = self.decision_timeout_s if timeout_s is None else max(0.0, float(timeout_s))
        default_status = self.default_status if default_status is None else default_status
        self._decision = None
        pending = self._pending
        self._pending = None
        if pending is not None:
            self._decision = pending
        self._waiting = self._decision is None
        default_used = False
        try:
            self.query_label.configure(text="monitor query received — judge from the cameras")
            self.until_label.configure(text=until_cond or "-")
            self.abort_label.configure(text=abort_cond or "-")
            self.status_label.configure(text="WAITING FOR YOUR VERDICT", fg="#ffd54a")
            self.root.deiconify()
            self.root.lift()
            try:
                self.root.attributes("-topmost", True)
            except Exception:
                pass
            self.root.update_idletasks()
            self.root.update()
            try:
                self.root.focus_force()
            except Exception:
                pass
        except tk.TclError:
            self.alive = False
        deadline = time.monotonic() + timeout_s
        while self.alive and self._decision is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._decision = default_status
                default_used = True
                break
            try:
                self.status_label.configure(
                    text=f"WAITING FOR YOUR VERDICT  (auto {default_status.value} in {remaining:.2f} s)",
                    fg="#ffd54a",
                )
            except Exception:
                pass
            try:
                self.root.update()
            except tk.TclError:
                self.alive = False
                break
            time.sleep(min(0.02, max(0.0, remaining)))
        self._waiting = False
        status = self._decision if self._decision is not None else default_status
        self._decision = None
        try:
            text = f"verdict: {status.value.upper()}"
            if default_used:
                text += f" (default — no input within {timeout_s * 1000:.0f} ms)"
            if self.latency_ms:
                text += f"; stops the robot after {self.latency_ms:.0f} ms virtual latency"
            self.query_label.configure(text="between queries — wait for the next condition")
            self.until_label.configure(text="—")
            self.abort_label.configure(text="—")
            self.status_label.configure(text=text, fg=_STATUS_COLORS.get(status, "#dddddd"))
            self.root.update_idletasks()
            self.root.update()
        except Exception:
            pass
        return status

    def set_notice(self, text: str, color: str = "#dddddd") -> None:
        """Update the status line while no monitor query is pending."""
        if self.alive and self.root is not None:
            try:
                self.status_label.configure(text=text, fg=color)
                self.root.update_idletasks()
                self.root.update()
            except Exception:
                pass

    def wait_for_start(self, prompt_text: str = "READY — press Enter (or click any button) to start") -> bool:
        """Optional one-time ready gate before the episode: blocks until a key/click (Esc or closing cancels)."""
        if not self.alive or self.root is None:
            return False
        tk = self._tk
        self._decision = None
        self._pending = None
        self._waiting = True
        try:
            self.until_label.configure(text="(not started)")
            self.abort_label.configure(text="(not started)")
            self.status_label.configure(text=prompt_text, fg="#ffd54a")
            self.root.deiconify()
            self.root.lift()
            try:
                self.root.attributes("-topmost", True)
            except Exception:
                pass
            self.root.update_idletasks()
            self.root.update()
            try:
                self.root.focus_force()
            except Exception:
                pass
        except tk.TclError:
            self.alive = False
        while self.alive and self._decision is None:
            try:
                self.root.update()
            except tk.TclError:
                self.alive = False
                break
            time.sleep(0.01)
        self._waiting = False
        decision = self._decision
        self._decision = None
        if not self.alive:
            return False
        start_ok = decision is not MonitorStatus.ABORT
        try:
            self.query_label.configure(
                text="episode started — wait for the next monitor query" if start_ok else "episode cancelled"
            )
            self.until_label.configure(text="—")
            self.abort_label.configure(text="—")
            self.status_label.configure(
                text=(
                    "STARTED — running; wait for the next monitor query"
                    if start_ok
                    else "CANCELLED — episode not started"
                ),
                fg="#33ff99" if start_ok else "#ff6b6b",
            )
            self.root.update_idletasks()
            self.root.update()
        except Exception:
            pass
        return start_ok

    def close(self) -> None:
        self.alive = False
        if self.root is not None:
            try:
                self.root.destroy()
            except Exception:
                pass
            self.root = None
