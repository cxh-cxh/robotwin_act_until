"""Telemetry + HUD diagnostic package: telemetry.json, meta.json, video_hud.mp4, keyframes/, human_feedback.md."""
from __future__ import annotations

import json
import re
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .monitor_runtime import MonitorConfig

VIDEO_SIZE = (960, 540)
LEFT_W = 540
PANEL_W = 320
PANEL_H = 240
GRAPH_WINDOW_S = 6.0

_BORDER_COLORS = {
    "SAMPLE": (255, 215, 0),
    "TRIGGER_COMPLETE": (40, 200, 80),
    "TRIGGER_ABORT": (225, 55, 55),
    "SETTLED": (70, 150, 255),
}

_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
]


def _sanitize(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name)).strip("_")
    return cleaned or "phase"


def _load_font(size: int):
    for path in _FONT_CANDIDATES:
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            continue
    try:
        return ImageFont.load_default(size=size)  # Pillow >= 10.1
    except Exception:
        return ImageFont.load_default()


def _wrap_text(text: str, width: int) -> list[str]:
    words = str(text).split()
    if not words:
        return [""]
    lines: list[str] = []
    cur = words[0]
    for w in words[1:]:
        if len(cur) + 1 + len(w) <= width:
            cur = f"{cur} {w}"
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines


class TelemetryRecorder:
    """Streams HUD video frames during the episode and writes the diagnostic bundle at the end."""

    def __init__(
        self,
        out_dir: str,
        meta: dict[str, Any],
        monitor_cfg: MonitorConfig,
        video: bool = True,
        fps: float = 12.0,
        video_size: tuple[int, int] = VIDEO_SIZE,
    ):
        self.out_dir = Path(out_dir)
        self.keyframes_dir = self.out_dir / "keyframes"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.keyframes_dir.mkdir(parents=True, exist_ok=True)
        self.meta = dict(meta)
        self.cfg = monitor_cfg
        self.fps = float(fps)
        self.video_size = tuple(video_size)
        self.video_enabled = bool(video)
        self.phases: list[dict[str, Any]] = []
        self._by_id: dict[int, dict[str, Any]] = {}
        self._current: Optional[dict[str, Any]] = None
        self.probe_history: list[dict[str, Any]] = []
        self.perception: list[dict[str, Any]] = []
        self._latest_obs: Optional[dict[str, np.ndarray]] = None
        self._latest_obs_time: Optional[float] = None
        self._latest_time = 0.0
        self._latest_ee = [0.0, 0.0, 0.0]
        self._latest_speed = 0.0
        self._last_sample_time: Optional[float] = None
        self._trigger_time: Optional[float] = None
        self._trigger_status: Optional[str] = None
        self._trigger_ee: Optional[list[float]] = None
        self._settled_time: Optional[float] = None
        self._last_video_time: Optional[float] = None
        self._frame_count = 0
        self._writer = None
        self._video_path = self.out_dir / "video_hud.mp4"
        self._fonts: dict[int, Any] = {}
        self._finished = False
        if self.video_enabled:
            self._open_writer()

    # ------------------------------------------------------------------ video writer

    def _open_writer(self) -> None:
        try:
            import imageio_ffmpeg

            self._writer = imageio_ffmpeg.write_frames(
                str(self._video_path),
                self.video_size,
                fps=self.fps,
                pix_fmt_in="rgb24",
                pix_fmt_out="yuv420p",
                macro_block_size=1,
                ffmpeg_log_level="error",
            )
            self._writer.send(None)
        except Exception:
            self._writer = None
            self.video_enabled = False

    def _font(self, size: int):
        if size not in self._fonts:
            self._fonts[size] = _load_font(size)
        return self._fonts[size]

    def _emit_video(self, sim_time: float, force: bool = False) -> None:
        if not self.video_enabled or self._writer is None:
            return
        if not force and self._last_video_time is not None and sim_time - self._last_video_time < 1.0 / self.fps:
            return
        frame = self._render_hud_frame(sim_time)
        try:
            self._writer.send(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
            self._last_video_time = sim_time
            self._frame_count += 1
        except Exception:
            self._writer = None
            self.video_enabled = False

    # ------------------------------------------------------------------ phase API

    def begin_phase(self, phase_id: int, phase_name: str, kind: str, until: Optional[str] = None, abort_if: Optional[str] = None) -> None:
        phase = {
            "phase_id": phase_id,
            "phase_name": phase_name,
            "kind": kind,
            "until": until,
            "abort_if": abort_if,
            "start_time_s": None,
            "events": [],
            "trajectory": [],
            "samples": [],
            "summary": {},
            "keyframe_events": {},
            "keyframes": None,
            "_sample_frames": {},
            "_kf_frames": {},
        }
        self.phases.append(phase)
        self._by_id[phase_id] = phase
        self._current = phase
        self._trigger_time = None
        self._trigger_status = None
        self._trigger_ee = None
        self._settled_time = None
        self._last_sample_time = None
        self._latest_obs = None
        self._latest_obs_time = None

    def observe(self, phase_id: int, sim_time: float, ee_pose: Any, speed: float, frames: Optional[dict[str, np.ndarray]] = None) -> None:
        phase = self._by_id.get(phase_id)
        if phase is None:
            return
        ee = ee_pose.to_list() if hasattr(ee_pose, "to_list") else list(ee_pose)
        point = {
            "t": round(float(sim_time), 6),
            "ee": [round(float(v), 5) for v in ee[:3]],
            "speed": round(float(speed), 5),
        }
        phase["trajectory"].append(point)
        if phase["start_time_s"] is None:
            phase["start_time_s"] = round(float(sim_time), 6)
        self._latest_time = float(sim_time)
        self._latest_ee = point["ee"]
        self._latest_speed = float(speed)
        if frames is not None:
            self._latest_obs = frames
            self._latest_obs_time = float(sim_time)
            if "phase_start" not in phase["_kf_frames"]:
                phase["_kf_frames"]["phase_start"] = frames
        self._emit_video(float(sim_time))

    def record_sample(self, phase_id: int, reading: Any, frames: Optional[dict[str, np.ndarray]] = None) -> None:
        phase = self._by_id.get(phase_id)
        if phase is None:
            return
        t_s = round(float(reading.sample_time_s), 6)
        rec = {
            "sample_time_s": t_s,
            "deliver_time_s": round(float(reading.deliver_time_s), 6),
            "status": reading.status.value if hasattr(reading.status, "value") else str(reading.status),
            "prob": round(float(reading.prob), 6),
            "abort_prob": round(float(reading.abort_prob), 6),
            "raw_output": str(getattr(reading, "raw_output", "")),
            "delivered": False,
        }
        phase["samples"].append(rec)
        if frames is not None:
            phase["_sample_frames"][t_s] = frames
            if "phase_start" not in phase["_kf_frames"]:
                phase["_kf_frames"]["phase_start"] = frames
        self._last_sample_time = t_s

    def record_delivery(self, phase_id: int, reading: Any) -> None:
        phase = self._by_id.get(phase_id)
        if phase is None:
            return
        t_s = round(float(reading.sample_time_s), 6)
        for rec in phase["samples"]:
            if abs(rec["sample_time_s"] - t_s) < 1e-6:
                rec["delivered"] = True
                break
        self.probe_history.append(
            {
                "t": round(float(reading.deliver_time_s), 6),
                "phase_id": phase_id,
                "sample_time_s": t_s,
                "deliver_time_s": round(float(reading.deliver_time_s), 6),
                "prob": round(float(reading.prob), 6),
                "abort_prob": round(float(reading.abort_prob), 6),
                "status": reading.status.value if hasattr(reading.status, "value") else str(reading.status),
            }
        )

    def observe_trace(self, phase_id: int, points: list[dict]) -> None:
        phase = self._by_id.get(phase_id)
        if phase is None:
            return
        for pt in points:
            clean = {
                "t": round(float(pt["t"]), 6),
                "ee": [round(float(v), 5) for v in list(pt["ee"])[:3]],
                "speed": round(float(pt.get("speed", 0.0)), 5),
            }
            phase["trajectory"].append(clean)
            self._latest_time = clean["t"]
            self._latest_ee = clean["ee"]
            self._latest_speed = clean["speed"]

    def mark(self, phase_id: int, name: str, status: Optional[str] = None, sample_time_s: Optional[float] = None) -> None:
        phase = self._by_id.get(phase_id)
        if phase is None:
            return
        phase["events"].append(
            {
                "name": name,
                "time_s": round(float(self._latest_time), 6),
                "status": status,
                "sample_time_s": None if sample_time_s is None else round(float(sample_time_s), 6),
            }
        )
        if name == "trigger":
            self._trigger_time = float(self._latest_time)
            self._trigger_status = status or "complete"
            self._trigger_ee = list(self._latest_ee)
            phase["keyframe_events"]["trigger_deliver_time_s"] = round(float(self._latest_time), 6)
            if sample_time_s is not None:
                phase["keyframe_events"]["trigger_sample_time_s"] = round(float(sample_time_s), 6)
                frame = phase["_sample_frames"].get(round(float(sample_time_s), 6))
                if frame is not None:
                    phase["_kf_frames"]["trigger_sample"] = frame
            if self._latest_obs_time == self._latest_time and self._latest_obs:
                phase["_kf_frames"]["trigger_deliver"] = self._latest_obs
            self._emit_video(float(self._latest_time), force=True)
        elif name == "settled":
            self._settled_time = float(self._latest_time)
            phase["keyframe_events"]["settled_time_s"] = round(float(self._latest_time), 6)
            if self._latest_obs_time == self._latest_time and self._latest_obs:
                phase["_kf_frames"]["settled"] = self._latest_obs
            self._emit_video(float(self._latest_time), force=True)

    def end_phase(self, phase_id: int, summary: dict[str, Any]) -> None:
        phase = self._by_id.get(phase_id)
        if phase is None:
            return
        phase["summary"] = dict(summary)
        phase["keyframe_events"].setdefault("phase_start_time_s", phase["start_time_s"])
        if phase["_kf_frames"]:
            try:
                phase["keyframes"] = self._write_keyframe_mosaic(phase)
            except Exception:
                phase["keyframes"] = None
        if self._current is phase:
            self._current = None
        self._emit_video(float(self._latest_time), force=True)

    # ------------------------------------------------------------------ HUD rendering

    def _border_state(self, sim_time: float) -> tuple[Optional[str], Optional[str]]:
        if self._trigger_time is not None and self._settled_time is None:
            kind = "TRIGGER_" + ("ABORT" if self._trigger_status == "abort" else "COMPLETE")
            return kind, f"TRIGGER ({self._trigger_status})"
        if self._settled_time is not None and abs(sim_time - self._settled_time) <= 0.3:
            return "SETTLED", "SETTLED"
        if self._last_sample_time is not None and abs(sim_time - self._last_sample_time) <= 0.1:
            return "SAMPLE", "SAMPLE"
        return None, None

    def _compose_obs_panel(self, obs: Optional[dict[str, np.ndarray]], size: tuple[int, int], bg=(12, 13, 17)) -> Image.Image:
        w, h = size
        panel = Image.new("RGB", (w, h), bg)
        if not obs:
            draw = ImageDraw.Draw(panel)
            draw.text((10, h // 2 - 8), "no monitor frame", fill=(150, 150, 150), font=self._font(16))
            return panel
        frames = [obs[c] for c in self.cfg.cameras if c in obs and obs[c] is not None]
        if not frames:
            frames = [obs[k] for k in obs if obs[k] is not None]
        if not frames:
            return panel
        n = len(frames)
        if n == 1:
            img = Image.fromarray(np.asarray(frames[0], dtype=np.uint8)).convert("RGB")
            img.thumbnail((w, h), Image.BILINEAR)
            panel.paste(img, ((w - img.size[0]) // 2, (h - img.size[1]) // 2))
        else:
            each_h = max(1, (h - 2 * (n - 1)) // n)
            each_w = w
            y = 0
            for frame in frames:
                img = Image.fromarray(np.asarray(frame, dtype=np.uint8)).convert("RGB")
                # preserve aspect by letterboxing to each_w x each_h
                scale = min(each_w / img.size[0], each_h / img.size[1])
                new_size = (max(1, int(img.size[0] * scale)), max(1, int(img.size[1] * scale)))
                img = img.resize(new_size, Image.BILINEAR)
                panel.paste(img, ((each_w - new_size[0]) // 2, y + (each_h - new_size[1]) // 2))
                y += each_h + 2
        return panel

    def _write_keyframe_mosaic(self, phase: dict[str, Any]) -> Optional[str]:
        keys = ["phase_start", "trigger_sample", "trigger_deliver", "settled"]
        kf = phase["_kf_frames"]
        fallback = kf.get("phase_start") or next(iter(kf.values()), None)
        width = PANEL_W * 2 + 30
        height = PANEL_H * 2 + 96
        canvas = Image.new("RGB", (width, height), (18, 20, 26))
        draw = ImageDraw.Draw(canvas)
        summary = phase.get("summary", {})
        title = (
            f"phase {phase['phase_id']}: {phase['phase_name']} | stopped_by={summary.get('stopped_by')} "
            f"| overshoot={summary.get('brake_overshoot_m', 0.0)} m"
        )
        draw.text((10, 10), title, fill=(235, 235, 235), font=self._font(15))
        for idx, key in enumerate(keys):
            col = idx % 2
            row = idx // 2
            x = 10 + col * (PANEL_W + 10)
            y = 56 + row * (PANEL_H + 28)
            draw.text((x, y - 18), key, fill=(230, 210, 120), font=self._font(13))
            obs = kf.get(key)
            panel = self._compose_obs_panel(obs if obs is not None else fallback, (PANEL_W, PANEL_H))
            if obs is None:
                d2 = ImageDraw.Draw(panel)
                d2.text((8, 8), "(fallback frame)", fill=(180, 120, 120), font=self._font(12))
            canvas.paste(panel, (x, y))
        filename = f"phase_{int(phase['phase_id']):02d}_{_sanitize(phase['phase_name'])}.png"
        canvas.save(self.keyframes_dir / filename)
        return f"keyframes/{filename}"

    def _render_hud_frame(self, sim_time: float) -> Image.Image:
        W, H = self.video_size
        img = Image.new("RGB", (W, H), (18, 20, 26))
        draw = ImageDraw.Draw(img)

        # ---- left: strictly monitor-visible views ----
        left = self._compose_obs_panel(self._latest_obs, (LEFT_W, H), bg=(10, 11, 15))
        img.paste(left, (0, 0))
        cam_names = [c for c in self.cfg.cameras if self._latest_obs and c in self._latest_obs]
        draw.text(
            (12, H - 24),
            f"monitor view: {','.join(cam_names) if cam_names else '(none)'} @ {self.cfg.resolution[0]}x{self.cfg.resolution[1]}",
            fill=(200, 200, 200),
            font=self._font(12),
        )
        border_key, border_text = self._border_state(sim_time)
        if border_key is not None:
            color = _BORDER_COLORS[border_key]
            draw.rectangle([3, 3, LEFT_W - 4, H - 4], outline=color, width=7)
            tw = draw.textlength(border_text, font=self._font(16))
            draw.rectangle([12, 12, 24 + int(tw), 40], fill=color)
            draw.text((18, 16), border_text, fill=(15, 15, 15), font=self._font(16))

        # ---- right: HUD text + p(t) curve ----
        x0 = LEFT_W
        draw.rectangle([x0, 0, W, H], fill=(23, 26, 34))
        pad = 16
        tx = x0 + pad
        y = 12
        phase = None
        if self._current is not None:
            phase = self._current
        elif self.phases:
            phase = self.phases[-1]
        name = phase["phase_name"] if phase else "-"
        pid = phase["phase_id"] if phase else "-"
        draw.text((tx, y), f"Phase {pid}: {name}", fill=(245, 245, 245), font=self._font(18))
        y += 30
        until_text = (phase.get("until") if phase else None) or "-"
        for line in _wrap_text(f"until: {until_text}", 44)[:2]:
            draw.text((tx, y), line, fill=(170, 230, 170), font=self._font(13))
            y += 18
        abort_text = (phase.get("abort_if") if phase else None) or "-"
        for line in _wrap_text(f"abort_if: {abort_text}", 44)[:2]:
            draw.text((tx, y), line, fill=(240, 160, 160), font=self._font(13))
            y += 18
        y += 4
        draw.text((tx, y), f"v = {self._latest_speed:.3f} m/s    t = {sim_time:.2f} s", fill=(220, 220, 220), font=self._font(14))
        y += 24
        last = self.probe_history[-1] if self.probe_history else None
        if last is not None:
            draw.text(
                (tx, y),
                f"p_complete = {last['prob']:.2f}   p_abort = {last['abort_prob']:.2f}   [{last['status']}]",
                fill=(235, 235, 235),
                font=self._font(14),
            )
            y += 22
            draw.text(
                (tx, y),
                f"last sample t={last['sample_time_s']:.2f} -> delivered t={last['deliver_time_s']:.2f}",
                fill=(190, 190, 190),
                font=self._font(12),
            )
            y += 20
        if self._trigger_time is not None and self._trigger_ee is not None:
            travel = float(np.linalg.norm(np.asarray(self._latest_ee) - np.asarray(self._trigger_ee)))
            draw.text(
                (tx, y),
                f"brake travel since trigger: {travel * 100:.1f} cm",
                fill=(255, 215, 0),
                font=self._font(13),
            )
            y += 20

        # graph
        gx0, gy0, gx1, gy1 = x0 + 45, 280, W - 20, 475
        draw.rectangle([gx0, gy0, gx1, gy1], fill=(14, 16, 21), outline=(70, 74, 86))
        for frac in (0.0, 0.5, 1.0):
            yy = int(gy1 - frac * (gy1 - gy0))
            draw.line([gx0, yy, gx1, yy], fill=(45, 48, 58), width=1)
            draw.text((gx0 - 34, yy - 7), f"{frac:.1f}", fill=(150, 150, 150), font=self._font(10))
        # threshold lines
        for th, color in ((self.cfg.th_complete, (70, 140, 90)), (self.cfg.th_abort, (150, 80, 80))):
            yy = int(gy1 - th * (gy1 - gy0))
            for xx in range(gx0, gx1, 10):
                draw.line([xx, yy, min(xx + 5, gx1), yy], fill=color, width=1)
        t_end = max([sim_time] + [p["t"] for p in self.probe_history] + [1.0])
        t_begin = max(0.0, t_end - GRAPH_WINDOW_S)

        def map_xy(t: float, value: float) -> tuple[int, int]:
            fx = (t - t_begin) / (t_end - t_begin)
            fx = max(0.0, min(1.0, fx))
            return int(gx0 + fx * (gx1 - gx0)), int(gy1 - max(0.0, min(1.0, value)) * (gy1 - gy0))

        pts = [p for p in self.probe_history if p["t"] >= t_begin - 0.5]
        if len(pts) >= 1:
            for key, color in (("prob", (70, 210, 120)), ("abort_prob", (235, 95, 95))):
                line = [map_xy(p["t"], p[key]) for p in pts]
                if len(line) >= 2:
                    draw.line(line, fill=color, width=2)
                for px, py in line:
                    draw.ellipse([px - 3, py - 3, px + 3, py + 3], fill=color)
            if self._trigger_time is not None and t_begin <= self._trigger_time <= t_end:
                txp, _ = map_xy(self._trigger_time, 0.0)
                tcol = (40, 200, 80) if self._trigger_status != "abort" else (225, 55, 55)
                draw.line([txp, gy0, txp, gy1], fill=tcol, width=2)
        else:
            draw.text((gx0 + 10, gy0 + 10), "waiting for p(t) samples...", fill=(130, 130, 130), font=self._font(12))
        draw.text((x0 + pad, 482), "p_complete (green)  p_abort (red)  threshold (dashed)", fill=(170, 170, 170), font=self._font(11))
        meta_line = (
            f"{self.meta.get('task', '-')} seed={self.meta.get('seed', '-')} | "
            f"{self.cfg.name} tau={self.cfg.latency_ms:.0f}ms cams={','.join(self.cfg.cameras)}"
        )
        draw.text((x0 + pad, H - 24), meta_line, fill=(150, 155, 170), font=self._font(11))
        return img

    # ------------------------------------------------------------------ finish / files

    def record_perception(self, query, frame, detections, anchors, table_z, *, sim_time=None, error=None):
        """Save an off-line detector view; never feed it to the human monitor or its HUD."""
        image = Image.fromarray(frame.rgb)
        draw = ImageDraw.Draw(image)
        for detection in detections if isinstance(detections, list) else ():
            try:
                x0, y0, x1, y1 = map(int, detection["bbox_xyxy"])
                if x1 >= x0 and y1 >= y0:
                    draw.rectangle((x0, y0, x1, y1), outline="#ffad49", width=1)
            except (KeyError, ValueError, TypeError, OverflowError):
                continue
        for anchor in anchors:
            x0, y0, x1, y1 = anchor.bbox_xyxy
            draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline="#45ff9a", width=2)
            score = "" if anchor.confidence is None else f" {anchor.confidence:.2f}"
            draw.text((x0, max(0, y0 - 12)), f"{anchor.label}{score}", fill="#45ff9a", font=self._font(11))
        path = Path("perception") / f"{len(self.perception) + 1:03d}_{_sanitize(frame.camera)}.png"
        (self.out_dir / path.parent).mkdir(exist_ok=True)
        image.save(self.out_dir / path)
        self.perception.append({
            "query": query, "camera": frame.camera, "sim_time_s": sim_time, "table_z": table_z,
            "detections": detections, "anchors": [asdict(anchor) for anchor in anchors],
            "image": path.as_posix(), "error": error,
        })

    @staticmethod
    def _clean_phase(phase: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in phase.items() if not str(k).startswith("_")}

    def finish(self, success: bool, extra: Optional[dict[str, Any]] = None) -> None:
        if self._finished:
            return
        if self._writer is not None:
            try:
                self._writer.close()
            except Exception:
                pass
            self._writer = None
        telemetry = {
            "schema_version": 1,
            "task": self.meta.get("task"),
            "seed": self.meta.get("seed"),
            "exp_id": self.meta.get("exp_id"),
            "policy": self.meta.get("policy"),
            "monitor": self.cfg.to_dict(),
            "success": bool(success),
            "probe_history": self.probe_history,
            "perception": self.perception,
            "phases": [self._clean_phase(p) for p in self.phases],
        }
        (self.out_dir / "telemetry.json").write_text(json.dumps(telemetry, ensure_ascii=False, indent=2), encoding="utf-8")

        meta = dict(self.meta)
        meta["success"] = bool(success)
        meta["finished_at"] = datetime.now().isoformat(timespec="seconds")
        meta["monitor"] = self.cfg.to_dict()
        meta["num_phases"] = len(self.phases)
        meta["phase_summaries"] = [
            {
                "phase_id": p["phase_id"],
                "phase_name": p["phase_name"],
                "kind": p["kind"],
                "stopped_by": p["summary"].get("stopped_by"),
                "brake_overshoot_m": p["summary"].get("brake_overshoot_m"),
            }
            for p in self.phases
        ]
        if extra:
            meta.update(extra)
        (self.out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

        (self.out_dir / "human_feedback.md").write_text(self._feedback_template(), encoding="utf-8")
        self._finished = True

    def _feedback_template(self) -> str:
        task = self.meta.get("task", "<task>")
        exp_id = self.meta.get("exp_id", "<exp_id>")
        return f"""# Human feedback — {task} / {exp_id}

> 轮次 Round: ___（第 1–2 轮 = 纯现象观察反馈，禁止直接给代码改法；第 3–5 轮 = 三路归因引导反馈）

## Round 1–2 · 客观现象（只写看到的现象）
- 阶段 / phase:
- monitor 看到了什么（p_complete 曲线、震荡、UNKNOWN 比例、遮挡情况）:
- 停止原因 / brake overshoot（m）:
- 最终结果（成功 / 失败表现）:
- 其它观察:

## Round 3–5 · 三路归因（勾选主因，并写依据）
- [ ] 路径/物理错（即便在理想停止时刻也到不了目标）→ 改 act 的路径/方向/粗定位
- [ ] 时序/延迟错（存在有效停止窗口，但延迟/惯性停晚了、冲过头）→ 触发 ③ 动力学与带宽重构
- [ ] 观测/语义错（p(t) 震荡、被遮挡漏报、视觉歧义误报）→ 触发 ①②④，禁止加像素阈值补丁
依据:

## 触发的重构算子（本轮 coding agent 实际完成的）
- [ ] ① 视野与避障重构（侧方接近 / 换接近角 / 观测姿态）
- [ ] ② 显化动作插入（微抬 / 轻推 / 停稳再检查）
- [ ] ③ 动力学与带宽重构（fast_then_slow / 局部减速 / 物理漏斗 / 提前量）
- [ ] ④ 等价条件与阶段重构（换视觉信噪比更高的代理谓词 / 拆短里程碑）

## 反馈画像更新（写入 agent_workspace/{task}/feedback_profile.md）
- 该 monitor 的实测延迟 / 遮挡规律 / 高-低信噪比条件:
"""
