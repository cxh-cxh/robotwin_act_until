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
- **Frozen RGB-D perception**: the policy receives `CoarseAnchor`s through `ctx.locate(...)` and
  uses robot proprioception. `telemetry.json` and `perception/` record the detector's diagnostics.
  Simulator truth is used by the runner's scoring (`env.check_success()`) after the episode.
- Test: one real RoboTwin 2.0 episode per round on agilex-1; `seed = k` by default, or the
  prior seed for a targeted replay (RoboTwin seed = `100000 * (1 + seed)`), `configs/perceive_vision.yaml`, and a live human
  monitor (`configs/monitor_human_head_only.yaml` by default; `configs/monitor_human_iter.yaml` as a
  three-camera control; both have 200 ms virtual latency and a 250 ms sample interval).
- Human monitor controls: `Enter` = Complete, `Esc` = Abort, `U` = Unknown, `Space` = Continue.
  With no input, motion queries return Continue after 1 s; milestone checks return Unknown after 10 s.
  Latched input is cleared at phase boundaries.
- After each test the agent reads `telemetry.json`, `meta.json`, `human_feedback.md` and the keyframes,
  diagnoses the failure/success, records observations, and writes the next program version.

## Rounds

| Round | Program | Seed (rw seed) | Arm (visual) | Result | Diagnosis / change | Link |
|---|---|---|---|---|---|---|
| 1 | `policy_v1.py` | 1 (200000) | right | failed: Abort in placement descent | Lift verified; EE XY was ~36 mm from the destination anchor when placement descent started. | [Observation and evidence](round_01/observations.md) |
| 2 | `policy_v2.py` | 1 (200000) | pending | awaiting human start | Same-seed replay: correct XY once at 0.04 m/s if residual exceeds 10 mm; ask the monitor before lowering if still outside that threshold. | [Run record](round_02/round.json) |
