"""Clean coding-agent workspace: task requirement + initial frame + generic API reference + blank skeleton.

Nothing in the generated workspace exposes task-specific geometry, predicate vocabulary, strategy advice
or reference solutions. Those live on the operator side only (harness internals / legacy_gt/reference_policies/).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent

API_MD = r"""# Policy API (read-only harness reference)

You write robot control programs in Python against the `PolicyContext` API below.
Only `policy_v*.py` and `feedback_profile.md` in this workspace may be edited; `harness/` is read-only.

## Entry point

```python
def run_policy(ctx: PolicyContext, task_info: dict) -> None:
```

`task_info` contains only:

- `task` (str): task name
- `instruction` (str): natural-language task requirement (same as TASK.md)

## Static gate (the runner validates your file before executing it)

- Forbidden imports: `torch`, `torchvision`, `tensorflow`, `keras`, `onnxruntime`, `open3d`,
  `transformers`, `os`, `sys`, `subprocess`, `socket`, `pathlib`, `shutil`, `glob`, `io`,
  `importlib`, `pickle`, `ctypes`, `requests`, `httpx`, `urllib`
- Forbidden calls: `open`, `eval`, `exec`, `compile`, `__import__`, `input`, `breakpoint`, `getattr`,
  `setattr`, `delattr`, `hasattr`, `globals`, `locals`, `vars`
- Attribute names starting with `_` are forbidden (no private access)
- The module must define a top-level `run_policy` with exactly two positional parameters
- Allowed imports include `math`, `numpy`, pure-vision libraries such as `cv2`, `PIL`/`Pillow`,
  `scipy`, `skimage`, plus `harness.primitives` and `harness.schemas`

## Vision-only perception

There is no simulator-state access from the policy: no simulator-side object state, grasp poses,
functional points, segmentation labels or object-locator helper exist. All scene information must
come from RGB-D camera observations and robot proprioception.

- `get_camera_frame(camera: str = "head_camera") -> CameraFrame`
  Captures a fresh RGB-D observation and camera calibration at the current simulation time (does not
  advance the simulation). Available cameras: `"head_camera"`, `"left_camera"`, `"right_camera"`;
  the alias `"wrist"` selects the wrist camera of the arm chosen with `select_arm()`.
  `CameraFrame` fields:

  - `camera: str`
  - `rgb: np.ndarray` — `(H, W, 3)` uint8 RGB image
  - `depth_m: np.ndarray` — `(H, W)` float32 depth along the optical axis in metres; `0` where invalid
  - `intrinsic: np.ndarray` — `(3, 3)` float64 OpenCV pinhole matrix `[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]`
  - `extrinsic_cv: np.ndarray` — `(4, 4)` float64 OpenCV world-to-camera extrinsic as reported by the camera
  - `cam2world_gl: np.ndarray` — `(4, 4)` float64 OpenGL camera-to-world model matrix as reported by the camera
  - `world_points: np.ndarray` — `(H, W, 3)` float32 world-frame point map derived from the depth image and
    camera calibration; `(0, 0, 0)` where depth is invalid
  - convenience properties `width`, `height`, `fx`, `fy`, `cx`, `cy`

  The policy is free to use `world_points` directly or back-project `depth_m` with `intrinsic` and the
  camera pose. Camera frames are rendered from the simulator's camera sensors only.
- `select_arm(arm: str) -> None`
  Select the active arm (`"left"` or `"right"`). Must be called once before `get_ee_pose()` or any motion
  primitive; the choice is locked for the episode.
- `get_arm() -> str`
  Return the currently selected arm.
- `get_ee_pose() -> Pose3D`
  Current end-effector pose of the selected arm (robot proprioception).

## `PolicyContext`

### Blocking motion primitives (no monitor involved)

- `move_to(pose: Pose3D, speed: float = 0.20, phase_name: str = "") -> bool`
- `move_relative(dx: float = 0.0, dy: float = 0.0, dz: float = 0.0, d_rpy=(0, 0, 0), speed: float = 0.08, phase_name: str = "") -> bool`
- `set_gripper(open_ratio: float, phase_name: str = "") -> None`  (`1` = open, `0` = closed)

### Closed-loop monitor primitives

- `act_until(motion, until: str, abort_if: Optional[str] = None, speed: float = 0.08, speed_profile: str = "constant", timeout_s: float = 8.0, phase_name: str = "") -> ActResult`
  Executes `motion` while the monitor keeps evaluating the natural-language conditions `until` / `abort_if`
  on the camera view(s) allowed by the experiment's monitor configuration. The call returns when a delivered
  adjudication says Complete or Abort, or when `timeout_s`, the motion limit, or an IK/planning failure is hit.
  `speed_profile` is either `"constant"` or `"fast_then_slow"` (first 70% of the motion at `speed`, last 30%
  linearly reduced to 25% of `speed`).
- `check(condition: str, phase_name: str = "") -> MonitorReading`
  One blocking monitor evaluation; waits until the reading is delivered (the monitor latency elapses).
- `require(condition: str, phase_name: str = "") -> bool`  (`True` iff `check(condition).status == COMPLETE`)
- `nudge_until(target_relation: str, step_m: float = 0.015, max_steps: int = 8, phase_name: str = "") -> ActResult`
  Discrete relative visual alignment: probes small `+-x` / `+-y` Cartesian steps and keeps a step when the
  monitor's `prob` for `target_relation` improves; stops on Complete or after `max_steps` probes.

## Motion specs (`harness.schemas`)

- `Translate(axis="down" | "up" | "+x" | "-x" | "+y" | "-y" | "+z" | "-z", max_dist=0.10)`
  or `Translate(vec=(dx, dy, dz), max_dist=...)`
- `MoveToward(target: Pose3D | Anchor3D, max_dist: Optional[float] = None)`
  Straight-line motion toward the target position; uses the target's orientation when provided.
- `Rotate(axis="yaw", angle_rad=0.0)`
  In-place orientation command (no translation).

## Data types

- `Pose3D(x, y, z, roll=0.0, pitch=0.0, yaw=0.0, quat=None)`; `to_list() -> [x, y, z, qw, qx, qy, qz]`
  (use `quat=` to preserve an existing end-effector orientation exactly)
- `MonitorStatus`: `CONTINUE`, `COMPLETE`, `ABORT`, `UNKNOWN`
- `MonitorReading`: `phase_id, condition, sample_time_s, deliver_time_s, status, prob, abort_prob, raw_output`
  - `status` is the monitor adjudication: `complete` / `abort` stop `act_until`; `unknown` means the monitor
    is not confident; `continue` means keep going.
  - `prob`: monitor confidence that the condition is complete (0..1); `abort_prob`: confidence for abort.
  - `sample_time_s` is the simulation time a frame was sampled; `deliver_time_s = sample_time_s + latency`.
- `ActResult`: `phase_id, phase_name, stopped_by` (`"complete" | "abort" | "limit" | "timeout" | "ik_fail"`),
  `start_pose, trigger_pose, final_pose, brake_overshoot_m, elapsed_s, num_checks, min_prob, oscillation_count`

## Experiment outputs (diagnostics you read after a run)

One directory per episode contains:

- `meta.json`: `task, seed, policy, success, monitor, episode_time_s, error, ...`
- `telemetry.json`: per-phase `summary` (`stopped_by, elapsed_s, brake_overshoot_m, num_checks, min_prob,
  max_prob, oscillation_count, unknown_ratio`), `samples` (every sampled `MonitorReading` with a `delivered`
  flag), `trajectory` (time, end-effector position, speed), `events`, `keyframe_events`
- `video_hud.mp4`: left = camera view(s) the monitor is allowed to see; right = phase/condition text,
  end-effector speed and the `prob` / `abort_prob` curves; frame borders highlight SAMPLE / TRIGGER / SETTLED
- `keyframes/phase_XX_<name>.png`: 2x2 mosaic of `phase_start`, `trigger_sample`, `trigger_deliver`, `settled`
- `human_feedback.md`: structured human feedback for this episode
- `initial_frame.png`: initial camera image of the episode
"""

FEEDBACK_PROFILE_TEMPLATE = """# Feedback profile

> Cross-round notes about the monitor feedback channel (observed confidence/delay/visibility behaviour).
> Maintained by the coding agent / human operator across rounds. Keep it about the feedback channel, not
> task-specific coordinates.

## Observations

- 
"""


def render_task_md(task_name: str, instruction: str, success_description: str, seed: int, frame_size: tuple[int, int]) -> str:
    w, h = frame_size
    return f"""# Task: {task_name}

## Requirement

{instruction}

## Success

{success_description}

## Initial view

`initial_frame.png` — the robot's head-camera image at the start of the episode
(seed {seed}, {w}x{h} RGB).
"""


def policy_skeleton(task_name: str) -> str:
    return f'''"""Policy for task: {task_name}

Read API.md for the primitive reference. Only policy_v*.py and feedback_profile.md in this workspace may be edited.
"""
from harness.primitives import PolicyContext
from harness.schemas import MoveToward, Pose3D, Translate


def run_policy(ctx: PolicyContext, task_info: dict) -> None:
    # task_info == {{"task": ..., "instruction": ...}}
    # Generic structure:
    #   1) perceive from RGB-D cameras only:
    #      frame = ctx.get_camera_frame("head_camera")
    #      # frame.rgb, frame.depth_m, frame.world_points, frame.intrinsic, frame.extrinsic_cv
    #   2) choose the active arm from the visual observation:
    #      ctx.select_arm("left" or "right")
    #   3) act: ctx.move_to / ctx.move_relative / ctx.set_gripper
    #   4) close the loop with the monitor: ctx.act_until / ctx.check / ctx.require / ctx.nudge_until
    pass
'''


def write_agent_workspace(
    out_dir: str | Path,
    task_name: str,
    instruction: str,
    success_description: str,
    initial_frame: Optional[np.ndarray] = None,
    seed: int = 0,
    api_md: Optional[str] = None,
    skeleton: Optional[str] = None,
) -> dict[str, Any]:
    """Write the clean agent-visible workspace files. Returns a summary dict."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    frame_size = (0, 0)
    if initial_frame is not None:
        frame = np.asarray(initial_frame)
        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        frame = frame[:, :, :3]
        Image.fromarray(frame).save(out / "initial_frame.png")
        frame_size = (int(frame.shape[1]), int(frame.shape[0]))
    (out / "TASK.md").write_text(
        render_task_md(task_name, instruction, success_description, seed, frame_size), encoding="utf-8"
    )
    (out / "API.md").write_text(api_md if api_md is not None else API_MD, encoding="utf-8")
    (out / "policy_v0.py").write_text(skeleton if skeleton is not None else policy_skeleton(task_name), encoding="utf-8")
    fb = out / "feedback_profile.md"
    if not fb.exists():
        fb.write_text(FEEDBACK_PROFILE_TEMPLATE, encoding="utf-8")
    files = sorted(p.name for p in out.iterdir() if p.is_file())
    return {"out_dir": str(out), "task": task_name, "seed": seed, "instruction": instruction, "files": files}


def prepare_workspace(
    task_name: str,
    seed: int = 0,
    out_root: Optional[str | Path] = None,
    task_config: str = "demo_clean",
    robotwin_root: Optional[str] = None,
) -> dict[str, Any]:
    """Boot the task env once, capture the initial head-camera frame, write the clean workspace (RoboTwin host only)."""
    from .robotwin_env import build_task_env
    from .tasks import get_adapter

    adapter = get_adapter(task_name)
    out_root_path = Path(out_root) if out_root is not None else PROJECT_ROOT / "agent_workspace"
    env, _ = build_task_env(task_name, 100000 * (1 + int(seed)), config_name=task_config, root=robotwin_root)
    try:
        obs = env.get_obs()
        frame = np.asarray(obs["observation"]["head_camera"]["rgb"], dtype=np.uint8)
    finally:
        try:
            env.close_env()
        except Exception:
            pass
    return write_agent_workspace(
        out_root_path / task_name,
        task_name=adapter.name,
        instruction=adapter.instruction,
        success_description=adapter.success_description,
        initial_frame=frame,
        seed=seed,
    )
