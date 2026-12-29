"""Unified data contracts for the act_until harness (plan section 3.1)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Literal, Optional, Sequence, Union


class MonitorStatus(str, Enum):
    CONTINUE = "continue"
    COMPLETE = "complete"
    ABORT = "abort"
    UNKNOWN = "unknown"


@dataclass
class MonitorReading:
    phase_id: int
    condition: str
    sample_time_s: float  # sim time t_s when the frame was captured
    deliver_time_s: float  # effective time t_s + tau
    status: MonitorStatus
    prob: float  # p_complete in [0, 1]
    abort_prob: float = 0.0
    raw_output: str = ""


@dataclass
class ActResult:
    phase_id: int
    phase_name: str
    stopped_by: Literal["complete", "abort", "limit", "timeout", "ik_fail"]
    start_pose: list[float]  # [x, y, z, qw, qx, qy, qz]
    trigger_pose: list[float]
    final_pose: list[float]
    brake_overshoot_m: float
    elapsed_s: float
    num_checks: int
    min_prob: float
    oscillation_count: int


@dataclass
class StepOutcome:
    """Result of one control tick along a planned motion (driver protocol)."""

    s: float  # Cartesian distance travelled along the motion direction (m)
    speed: float  # commanded speed at this tick (m/s)
    done: bool = False  # planned path/limit reached
    blocked: Optional[str] = None  # None | "limit" | "ik_fail" | "timeout"


@dataclass
class BrakeOutcome:
    """Result of the physical braking ramp after a monitor trigger."""

    final_pose: "Pose3D"
    overshoot_m: float
    trace: list[dict] = field(default_factory=list)


ALOHA_TCP_OFFSET_M = 0.12  # get_*_tcp_pose() - get_*_ee_pose() along local +X in RoboTwin


@dataclass
class Pose3D:
    x: float
    y: float
    z: float
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    # Explicit (qw, qx, qy, qz). When set it is used verbatim by to_list(), because
    # the RPY roundtrip is lossy at gimbal lock (pitch = +-90deg, e.g. top-down grasps).
    quat: Optional[tuple[float, float, float, float]] = None

    def position(self) -> tuple[float, float, float]:
        return (self.x, self.y, self.z)

    @classmethod
    def top_down(cls, x: float, y: float, z: float, yaw: float = 0.0) -> "Pose3D":
        """Approach along world -Z; yaw rotates the jaws about world +Z."""
        return cls(x, y, z, pitch=math.pi / 2, yaw=yaw)

    @classmethod
    def side_grasp(cls, x: float, y: float, z: float, yaw: float = 0.0) -> "Pose3D":
        """Horizontal approach along (cos(yaw), sin(yaw), 0) in world coordinates."""
        return cls(x, y, z, yaw=yaw)

    def tcp_position(self) -> tuple[float, float, float]:
        """Aloha's nominal gripper center, 0.12 m along the controlled EE frame's +X."""
        _, _, _, w, x, y, z = self.to_list()
        return (
            self.x + ALOHA_TCP_OFFSET_M * (1 - 2 * (y*y + z*z)),
            self.y + ALOHA_TCP_OFFSET_M * (2 * (x*y + w*z)),
            self.z + ALOHA_TCP_OFFSET_M * (2 * (x*z - w*y)),
        )

    def to_list(self) -> list[float]:
        """Return [x, y, z, qw, qx, qy, qz] using ZYX (yaw-pitch-roll) Euler order."""
        if self.quat is not None:
            qw, qx, qy, qz = self.quat
            return [self.x, self.y, self.z, qw, qx, qy, qz]
        cr, sr = math.cos(self.roll / 2), math.sin(self.roll / 2)
        cp, sp = math.cos(self.pitch / 2), math.sin(self.pitch / 2)
        cy, sy = math.cos(self.yaw / 2), math.sin(self.yaw / 2)
        qw = cr * cp * cy + sr * sp * sy
        qx = sr * cp * cy - cr * sp * sy
        qy = cr * sp * cy + sr * cp * sy
        qz = cr * cp * sy - sr * sp * cy
        return [self.x, self.y, self.z, qw, qx, qy, qz]

    @classmethod
    def from_pose_list(cls, values: Sequence[float]) -> "Pose3D":
        x, y, z, qw, qx, qy, qz = list(values)[:7]
        roll = math.atan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy))
        pitch = math.asin(max(-1.0, min(1.0, 2 * (qw * qy - qz * qx))))
        yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        return cls(x, y, z, roll, pitch, yaw, quat=(qw, qx, qy, qz))


@dataclass(frozen=True)
class CameraFrame:
    """One RGB-D camera observation + calibration, captured at the current simulation time.

    Internal to the harness; contains rendered sensor data and calibration.
    """

    camera: str
    rgb: Any  # (H, W, 3) uint8
    depth_m: Any  # (H, W) float32, metres along the optical axis; 0 where invalid
    intrinsic: Any  # (3, 3) float64 OpenCV pinhole matrix [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
    extrinsic_cv: Any  # (4, 4) float64 OpenCV world->camera extrinsic (as reported by the camera)
    cam2world_gl: Any  # (4, 4) float64 OpenGL camera->world model matrix (as reported by the camera)
    world_points: Any  # (H, W, 3) float32 world-frame point map derived from RGB-D + calibration; 0 where invalid

    @property
    def width(self) -> int:
        return int(self.rgb.shape[1])

    @property
    def height(self) -> int:
        return int(self.rgb.shape[0])

    @property
    def fx(self) -> float:
        return float(self.intrinsic[0, 0])

    @property
    def fy(self) -> float:
        return float(self.intrinsic[1, 1])

    @property
    def cx(self) -> float:
        return float(self.intrinsic[0, 2])

    @property
    def cy(self) -> float:
        return float(self.intrinsic[1, 2])


@dataclass(frozen=True)
class CoarseAnchor:
    """Camera-derived visible-surface statistics in world metres; not a grasp pose."""

    label: str
    center: tuple[float, float, float]
    top_z: float
    bottom_z: float
    bbox_size: tuple[float, float, float]
    confidence: Optional[float]  # detector score; None for an unlabeled depth cluster
    camera: str
    on_border: bool
    valid_depth_ratio: float
    bbox_xyxy: tuple[int, int, int, int]  # half-open, native camera pixels


@dataclass
class Anchor3D:
    x: float
    y: float
    z: float
    label: str = ""
    yaw: float = 0.0
    quat: Optional[tuple[float, float, float, float]] = None

    def to_pose(self, z_offset: float = 0.0) -> Pose3D:
        if self.quat is not None:
            return Pose3D(self.x, self.y, self.z + z_offset, quat=self.quat)
        return Pose3D(self.x, self.y, self.z + z_offset, yaw=self.yaw)


@dataclass(frozen=True)
class Translate:
    """Move along an axis or an explicit vector for up to max_dist metres."""

    axis: str = ""
    vec: Optional[tuple[float, float, float]] = None
    max_dist: float = 0.10


@dataclass(frozen=True)
class MoveToward:
    """Move in a straight line toward a target pose/anchor/point."""

    target: Union[Pose3D, Anchor3D, tuple[float, float, float]]
    max_dist: Optional[float] = None


@dataclass(frozen=True)
class Rotate:
    """In-place rotation (orientation only; no translation)."""

    axis: str = "yaw"
    angle_rad: float = 0.0


MotionSpec = Union[Translate, MoveToward, Rotate]

_AXIS_VECTORS: dict[str, tuple[float, float, float]] = {
    "x": (1.0, 0.0, 0.0),
    "+x": (1.0, 0.0, 0.0),
    "-x": (-1.0, 0.0, 0.0),
    "y": (0.0, 1.0, 0.0),
    "+y": (0.0, 1.0, 0.0),
    "-y": (0.0, -1.0, 0.0),
    "z": (0.0, 0.0, 1.0),
    "+z": (0.0, 0.0, 1.0),
    "-z": (0.0, 0.0, -1.0),
    "up": (0.0, 0.0, 1.0),
    "down": (0.0, 0.0, -1.0),
}


def _target_position(target: Union[Pose3D, Anchor3D, Sequence[float]]) -> tuple[float, float, float]:
    if isinstance(target, (Pose3D, Anchor3D)):
        return (target.x, target.y, target.z)
    vals = list(target)
    if len(vals) < 3:
        raise ValueError("move target must provide x, y, z")
    return (float(vals[0]), float(vals[1]), float(vals[2]))


def resolve_motion(motion: MotionSpec, current_xyz: Sequence[float]) -> tuple[tuple[float, float, float], float]:
    """Return (unit_direction, total_dist) for a motion spec from the current EE position."""
    if isinstance(motion, Translate):
        if motion.vec is not None:
            vx, vy, vz = motion.vec
            norm = math.sqrt(vx * vx + vy * vy + vz * vz)
            if norm <= 1e-12:
                return (0.0, 0.0, 0.0), 0.0
            direction = (vx / norm, vy / norm, vz / norm)
        else:
            key = motion.axis.strip().lower()
            if key not in _AXIS_VECTORS:
                raise ValueError(f"unknown Translate axis: {motion.axis!r}")
            direction = _AXIS_VECTORS[key]
        return direction, max(0.0, float(motion.max_dist))
    if isinstance(motion, MoveToward):
        tx, ty, tz = _target_position(motion.target)
        dx, dy, dz = tx - current_xyz[0], ty - current_xyz[1], tz - current_xyz[2]
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        if dist <= 1e-12:
            return (0.0, 0.0, 0.0), 0.0
        direction = (dx / dist, dy / dist, dz / dist)
        total = dist if motion.max_dist is None else min(dist, max(0.0, float(motion.max_dist)))
        return direction, total
    if isinstance(motion, Rotate):
        return (0.0, 0.0, 0.0), 0.0
    raise TypeError(f"unsupported motion spec: {type(motion)!r}")


def count_oscillations(probs: Sequence[float], min_delta: float = 0.03) -> int:
    """Count direction reversals in a p(t) series (ignoring tiny jitter)."""
    reversals = 0
    last_sign = 0
    for a, b in zip(probs, probs[1:]):
        delta = b - a
        if abs(delta) < min_delta:
            continue
        sign = 1 if delta > 0 else -1
        if last_sign != 0 and sign != last_sign:
            reversals += 1
        last_sign = sign
    return reversals
