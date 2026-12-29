"""Virtual-clock delayed monitor channel and pluggable monitor backends (plan section 3.3)."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np
import yaml
from PIL import Image

from .schemas import MonitorReading, MonitorStatus

TOKEN_KEYS = ("A", "B", "C", "D")  # A=Continue, B=Complete, C=Abort, D=Unknown


@dataclass
class MonitorConfig:
    name: str
    latency_ms: float
    sample_interval_ms: float
    cameras: list[str]
    resolution: tuple[int, int] = (320, 240)
    backend: str = "vlm"
    th_complete: float = 0.65
    th_abort: float = 0.65
    th_conf: float = 0.55
    noise_std: float = 0.6
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def latency_s(self) -> float:
        return float(self.latency_ms) / 1000.0

    @property
    def sample_interval_s(self) -> float:
        return float(self.sample_interval_ms) / 1000.0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MonitorConfig":
        data = dict(data)
        known = {f for f in cls.__dataclass_fields__ if f != "extra"}
        kwargs = {k: v for k, v in data.items() if k in known}
        if "resolution" in kwargs and kwargs["resolution"] is not None:
            kwargs["resolution"] = tuple(int(v) for v in kwargs["resolution"])
        kwargs["cameras"] = list(kwargs.get("cameras", ["head"]))
        kwargs["extra"] = {k: v for k, v in data.items() if k not in known}
        return cls(**kwargs)

    @classmethod
    def from_yaml(cls, path: str) -> "MonitorConfig":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(yaml.safe_load(f))

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "name": self.name,
            "latency_ms": self.latency_ms,
            "sample_interval_ms": self.sample_interval_ms,
            "cameras": list(self.cameras),
            "resolution": list(self.resolution),
            "backend": self.backend,
            "th_complete": self.th_complete,
            "th_abort": self.th_abort,
            "th_conf": self.th_conf,
            "noise_std": self.noise_std,
        }
        d.update(self.extra)
        return d


def classify_probs(prob_complete: float, prob_abort: float, max_class_prob: float, cfg: MonitorConfig) -> MonitorStatus:
    if prob_complete >= cfg.th_complete:
        return MonitorStatus.COMPLETE
    if prob_abort >= cfg.th_abort:
        return MonitorStatus.ABORT
    if max_class_prob < cfg.th_conf:
        return MonitorStatus.UNKNOWN
    return MonitorStatus.CONTINUE


def _log_softmax(values: list[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr - np.max(arr)
    return arr - math.log(float(np.sum(np.exp(arr))))


def filter_and_resize(frames: dict[str, np.ndarray], cameras: list[str], resolution: tuple[int, int]) -> dict[str, np.ndarray]:
    """Keep only monitor-visible cameras and resize every frame to cfg.resolution = (w, h)."""
    w, h = int(resolution[0]), int(resolution[1])
    out: dict[str, np.ndarray] = {}
    for cam in cameras:
        if cam not in frames or frames[cam] is None:
            continue
        frame = np.asarray(frames[cam])
        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        img = Image.fromarray(frame[:, :, :3]).resize((w, h), Image.BILINEAR)
        out[cam] = np.asarray(img, dtype=np.uint8)
    return out


class BaseMonitor:
    """Backend protocol. query() returns a MonitorReading with deliver_time_s left to the channel."""

    def query(
        self,
        frames: dict[str, np.ndarray],
        until_cond: str,
        abort_cond: Optional[str],
        phase_id: int,
        sample_time_s: float,
    ) -> MonitorReading:  # pragma: no cover - interface
        raise NotImplementedError


class VLMMonitor(BaseMonitor):
    """Single-token 4-class classifier monitor (A=Continue, B=Complete, C=Abort, D=Unknown)."""

    def __init__(self, cfg: MonitorConfig, model_fn: Callable[[dict[str, np.ndarray], str, Optional[str]], dict[str, float]]):
        self.cfg = cfg
        self.model_fn = model_fn

    def query(self, frames, until_cond, abort_cond, phase_id, sample_time_s) -> MonitorReading:
        logprobs = self.model_fn(frames, until_cond, abort_cond)
        missing = [k for k in TOKEN_KEYS if k not in logprobs]
        if missing:
            raise ValueError(f"VLM model_fn missing token logprobs: {missing}")
        logits = [float(logprobs[k]) for k in TOKEN_KEYS]
        probs = np.exp(_log_softmax(logits))
        p_complete, p_abort = float(probs[1]), float(probs[2])
        max_prob = float(np.max(probs))
        status = classify_probs(p_complete, p_abort, max_prob, self.cfg)
        raw = " ".join(f"{k}={float(logprobs[k]):.3f}" for k in TOKEN_KEYS)
        return MonitorReading(
            phase_id=phase_id,
            condition=until_cond,
            sample_time_s=sample_time_s,
            deliver_time_s=0.0,
            status=status,
            prob=p_complete,
            abort_prob=p_abort,
            raw_output=raw,
        )


class SimOracleMonitor(BaseMonitor):
    """Day-1 oracle monitor: reads ground-truth condition evaluators + camera visibility + optional noise."""

    def __init__(
        self,
        cfg: MonitorConfig,
        evaluate_fn: Callable[[str], tuple[Optional[bool], float]],
        visibility_fn: Callable[[list[str], str], float],
        blind_spot: bool = True,
        noise_std: float = 0.0,
        seed: int = 0,
        blind_threshold: float = 0.35,
    ):
        self.cfg = cfg
        self.evaluate_fn = evaluate_fn
        self.visibility_fn = visibility_fn
        self.blind_spot = blind_spot
        self.noise_std = float(noise_std)
        self.blind_threshold = blind_threshold
        self.rng = np.random.default_rng(seed)

    def query(self, frames, until_cond, abort_cond, phase_id, sample_time_s) -> MonitorReading:
        truth_until, _ = self.evaluate_fn(until_cond)
        truth_abort = False
        if abort_cond:
            t_abort, _ = self.evaluate_fn(abort_cond)
            truth_abort = bool(t_abort)
        vis = self.visibility_fn(list(frames.keys()), until_cond) if self.blind_spot else 1.0
        if truth_until is None:
            status, prob, abort_prob, raw = MonitorStatus.UNKNOWN, 0.5, 0.5, "unrecognized_condition"
        elif vis < self.blind_threshold:
            status, prob, abort_prob, raw = MonitorStatus.UNKNOWN, 0.5, 0.5, f"occluded(vis={vis:.2f})"
        else:
            if self.noise_std > 0 and self.rng.random() < self.noise_std:
                truth_until = not truth_until
                if abort_cond:
                    truth_abort = not truth_abort
            if truth_abort:
                status, prob, abort_prob, raw = MonitorStatus.ABORT, 0.05, 0.95, "oracle:abort"
            elif truth_until:
                status, prob, abort_prob, raw = MonitorStatus.COMPLETE, 0.95, 0.05, "oracle:complete"
            else:
                status, prob, abort_prob, raw = MonitorStatus.CONTINUE, 0.05, 0.05, "oracle:continue"
        return MonitorReading(
            phase_id=phase_id,
            condition=until_cond,
            sample_time_s=sample_time_s,
            deliver_time_s=0.0,
            status=status,
            prob=prob,
            abort_prob=abort_prob,
            raw_output=raw,
        )


class OracleVLMProbe:
    """Local stand-in VLM: GT condition margin + camera visibility heuristic + logit noise -> 4-class logprobs.

    This is NOT a real VLM. It exists so the VLMMonitor logprob/threshold/UNKNOWN code path can be exercised
    end-to-end on the RoboTwin simulation before real weights (Qwen2.5-VL etc.) are wired in.
    """

    def __init__(
        self,
        evaluate_fn: Callable[[str], tuple[Optional[bool], float]],
        visibility_fn: Callable[[list[str], str], float],
        seed: int = 0,
        logit_noise: float = 0.6,
        margin_scale: float = 2.5,
        logit_scale: float = 4.0,
    ):
        self.evaluate_fn = evaluate_fn
        self.visibility_fn = visibility_fn
        self.rng = np.random.default_rng(seed)
        self.logit_noise = float(logit_noise)
        self.margin_scale = float(margin_scale)
        self.logit_scale = float(logit_scale)

    def __call__(self, frames, until_cond, abort_cond) -> dict[str, float]:
        cameras = list(frames.keys())
        truth_until, score_until = self.evaluate_fn(until_cond)
        vis = self.visibility_fn(cameras, until_cond) if cameras else 0.0
        noise_a = 0.0
        noise_b = float(self.rng.normal(0.0, self.logit_noise)) if self.logit_noise > 0 else 0.0
        noise_c = float(self.rng.normal(0.0, self.logit_noise)) if self.logit_noise > 0 else 0.0
        if truth_until is None:
            z_b = 0.0
        else:
            z_b = vis * self.logit_scale * math.tanh(self.margin_scale * score_until) + noise_b
        z_c = -5.0
        if abort_cond:
            truth_abort, score_abort = self.evaluate_fn(abort_cond)
            if truth_abort is not None:
                z_c = vis * self.logit_scale * math.tanh(self.margin_scale * score_abort) + noise_c
        z_a = noise_a
        z_d = -3.0
        lp = _log_softmax([z_a, z_b, z_c, z_d])
        return {k: float(lp[i]) for i, k in enumerate(TOKEN_KEYS)}


class HumanMonitor(BaseMonitor):
    """Degraded human-oracle probe: shows only monitor-visible frames, 4 keys: Space/Enter/Esc/U."""

    def __init__(
        self, cfg: MonitorConfig, input_fn: Optional[Callable[..., Any]] = None, *,
        milestone_input_fn: Optional[Callable[..., Any]] = None,
        clear_pending: Optional[Callable[[], None]] = None,
    ):
        self.cfg = cfg
        self.input_fn = input_fn or _default_human_input
        self.milestone_input_fn = milestone_input_fn
        self.clear_pending = clear_pending

    def query(self, frames, until_cond, abort_cond, phase_id, sample_time_s, *, milestone=False) -> MonitorReading:
        if milestone and self.milestone_input_fn is not None:
            timeout_s = float(self.cfg.extra.get("check_timeout_ms", 10000)) / 1000.0
            raw = self.milestone_input_fn(
                frames, until_cond, abort_cond, timeout_s=timeout_s, default_status=MonitorStatus.UNKNOWN,
            )
        else:
            raw = self.input_fn(frames, until_cond, abort_cond)
        status = _normalize_human_status(raw)
        prob = 0.95 if status is MonitorStatus.COMPLETE else 0.05
        abort_prob = 0.95 if status is MonitorStatus.ABORT else 0.05
        return MonitorReading(
            phase_id=phase_id,
            condition=until_cond,
            sample_time_s=sample_time_s,
            deliver_time_s=0.0,
            status=status,
            prob=prob,
            abort_prob=abort_prob,
            raw_output="human",
        )


def _normalize_human_status(raw: Any) -> MonitorStatus:
    if isinstance(raw, MonitorStatus):
        return raw
    if isinstance(raw, str):
        key = raw.strip().lower()
        for status in MonitorStatus:
            if status.value == key:
                return status
    raise ValueError(f"invalid human monitor input: {raw!r} (expected one of continue/complete/abort/unknown)")


def _default_human_input(frames: dict[str, np.ndarray], until_cond: str = "", abort_cond: Optional[str] = None) -> MonitorStatus:
    """Interactive viewer: terminal ANSI UI on a TTY, otherwise Tkinter window, otherwise console prompt."""
    import sys

    if sys.stdin.isatty() and sys.stdout.isatty():
        from .human_ui import terminal_human_query

        return terminal_human_query(frames, until_cond, abort_cond)
    try:
        import tkinter as tk
        from PIL import ImageTk

        root = tk.Tk()
        root.title("RoboTwin act_until monitor (Space=Continue Enter=Complete Esc=Abort U=Unknown)")
        imgs = [ImageTk.PhotoImage(Image.fromarray(f)) for f in frames.values()] or [None]
        label = tk.Label(root)
        if imgs[0] is not None:
            label.configure(image=imgs[0])
        label.pack()
        result = {"status": None}

        def pick(status):
            result["status"] = status
            root.destroy()

        root.bind("<space>", lambda e: pick(MonitorStatus.CONTINUE))
        root.bind("<Return>", lambda e: pick(MonitorStatus.COMPLETE))
        root.bind("<Escape>", lambda e: pick(MonitorStatus.ABORT))
        root.bind("u", lambda e: pick(MonitorStatus.UNKNOWN))
        root.bind("U", lambda e: pick(MonitorStatus.UNKNOWN))
        root.mainloop()
        if result["status"] is not None:
            return result["status"]
    except Exception:
        pass
    print(f"[HumanMonitor] until={until_cond!r} abort_if={abort_cond!r} frames={list(frames.keys())}")
    mapping = {"": MonitorStatus.CONTINUE, "c": MonitorStatus.COMPLETE, "q": MonitorStatus.ABORT, "u": MonitorStatus.UNKNOWN}
    choice = input("Enter=Continue, c=Complete, q=Abort, u=Unknown > ").strip().lower()
    return mapping.get(choice, MonitorStatus.CONTINUE)


class DelayedMonitorChannel:
    """Samples at simulation time t_s and delivers each reading strictly at t_s + latency_s (plan section 3.3)."""

    def __init__(self, backend: BaseMonitor, cfg: MonitorConfig):
        self.backend = backend
        self.cfg = cfg
        self.current_phase_id = 0
        self.inflight: list[MonitorReading] = []
        self.last_sample_time = -float("inf")

    def start_phase(self) -> int:
        self.current_phase_id += 1
        self.inflight.clear()  # phase version isolation: stale undelivered requests are voided
        self.last_sample_time = -float("inf")
        if isinstance(self.backend, HumanMonitor) and self.backend.clear_pending is not None:
            self.backend.clear_pending()
        return self.current_phase_id

    def sample_due(self, sim_time: float) -> bool:
        return sim_time - self.last_sample_time + 1e-12 >= self.cfg.sample_interval_s

    def visible(self, frames: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return filter_and_resize(frames, self.cfg.cameras, self.cfg.resolution)

    def maybe_sample(
        self,
        sim_time: float,
        frames: dict[str, np.ndarray],
        until_cond: str,
        abort_cond: Optional[str] = None,
        obs: Optional[dict[str, np.ndarray]] = None,
        *,
        milestone: bool = False,
    ) -> Optional[MonitorReading]:
        if not self.sample_due(sim_time):
            return None
        self.last_sample_time = sim_time
        if obs is None:
            obs = filter_and_resize(frames, self.cfg.cameras, self.cfg.resolution)
        args = (obs, until_cond, abort_cond, self.current_phase_id, sim_time)
        if milestone and isinstance(self.backend, HumanMonitor):
            reading = self.backend.query(*args, milestone=True)
        else:
            reading = self.backend.query(*args)
        reading.phase_id = self.current_phase_id
        reading.condition = until_cond
        reading.sample_time_s = sim_time
        reading.deliver_time_s = sim_time + self.cfg.latency_s
        self.inflight.append(reading)
        return reading

    def poll(self, sim_time: float) -> list[MonitorReading]:
        ready = [
            r
            for r in self.inflight
            if r.deliver_time_s <= sim_time + 1e-9 and r.phase_id == self.current_phase_id
        ]
        ready.sort(key=lambda r: r.deliver_time_s)
        self.inflight = [
            r
            for r in self.inflight
            if r.deliver_time_s > sim_time + 1e-9 and r.phase_id == self.current_phase_id
        ]
        return ready

    def next_delivery_time(self) -> Optional[float]:
        times = [r.deliver_time_s for r in self.inflight if r.phase_id == self.current_phase_id]
        return min(times) if times else None
