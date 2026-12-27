# Policy API (read-only harness reference)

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

- Forbidden imports: `cv2`, `PIL`/`Pillow`, `skimage`, `torch`, `torchvision`, `tensorflow`, `keras`,
  `onnxruntime`, `open3d`, `scipy`, `transformers`, `os`, `sys`, `subprocess`, `socket`, `pathlib`,
  `shutil`, `glob`, `io`, `importlib`, `pickle`, `ctypes`, `requests`, `httpx`, `urllib`
- Forbidden calls: `open`, `eval`, `exec`, `compile`, `__import__`, `input`, `breakpoint`, `getattr`,
  `setattr`, `delattr`, `hasattr`, `globals`, `locals`, `vars`
- Attribute names starting with `_` are forbidden (no private access)
- The module must define a top-level `run_policy` with exactly two positional parameters
- Allowed imports include `math`, `numpy`, `harness.primitives`, `harness.schemas`

## `PolicyContext`

### Perception

- `locate(obj_name: str) -> Anchor3D`
  Coarse 3D anchor provided by the experiment's perception source for the named object. Its position may
  carry the perception error configured for the experiment. `Anchor3D` fields: `x, y, z, label, yaw, quat`;
  `to_pose(z_offset: float = 0.0) -> Pose3D` returns a `Pose3D` at the anchor position shifted by `z_offset`
  (the anchor's suggested orientation is kept when present).
- `get_ee_pose() -> Pose3D`
  Current end-effector pose.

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
- `Anchor3D(x, y, z, label="", yaw=0.0, quat=None)`; `to_pose(z_offset=0.0) -> Pose3D`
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
