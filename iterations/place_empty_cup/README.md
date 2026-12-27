# place_empty_cup — pure-vision program iteration trajectory

This directory is the frozen record of the human-in-the-loop program iteration on `place_empty_cup`
under the **vision-only** harness. Each round has its own folder with the exact program that was run
(`policy_v{k}.py`), the run bundle (`meta.json`, `telemetry.json`, `human_feedback.md`), selected
`keyframes/`, and the agent's `observations.md`. Programs are frozen before a run and are never edited
in place afterwards.

## Protocol

- Task requirement and initial state: `agent_workspace/place_empty_cup/` (`TASK.md`, `initial_frame.png`,
  `API.md`, blank `policy_v0.py`). The agent writes one new program version per round in the clean
  workspace (`agent_workspace/place_empty_cup/policy_v{k}.py`); it is copied verbatim into
  `iterations/place_empty_cup/round_0k/` before the test.
- **Pure RGB-D perception only**: the policy receives `CameraFrame`s (`rgb`, `depth_m`, `intrinsic`,
  `extrinsic_cv`, `cam2world_gl`, `world_points`) from `ctx.get_camera_frame(...)`, selects the active
  arm with `ctx.select_arm(...)`, and uses robot proprioception (`ctx.get_ee_pose()`). The runner uses
  the vision-only `PolicyContext`; `locate()` / adapter anchors / `choose_grasp_pose` / functional points /
  GT oracle monitors are disabled on the policy path. Simulator truth is read only by the runner's scoring
  (`env.check_success()`) after the episode.
- Test: one real RoboTwin 2.0 episode per round on agilex-1 with fresh random placement
  (`seed = k` → RoboTwin `seed = 100000 * (1 + k)`), `configs/perceive_vision.yaml` (no synthetic locate
  bias; no scripted object relocation by default), and a live human monitor
  (`configs/monitor_human_iter.yaml`: 3 cameras, 200 ms virtual latency, 250 ms sample interval,
  non-blocking 1000 ms human wait, default Continue).
- Human monitor controls: `Enter` = Complete, `Esc` = Abort, `U` = Unknown, `Space` = Continue.
  With no input within the wait, the verdict defaults to Continue. A key pressed between queries is
  latched for the next query (the GUI shows it).
- After each test the agent reads `telemetry.json`, `meta.json`, `human_feedback.md` and the keyframes,
  diagnoses the failure/success, records observations, and writes the next program version.

## Rounds

| Round | Program | Seed (rw seed) | Arm (visual) | Result | Diagnosis / change | Link |
|---|---|---|---|---|---|---|
| 1 | `policy_v1.py` | 1 (200000) | selected by policy from RGB-D | pending | from blank template: head RGB-D table-plane segmentation, cup = tall blue component, coaster = flat disk; constant speeds; monitor stop + lift/place checks | `round_01/` |
