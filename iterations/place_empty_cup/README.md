# place_empty_cup — program iteration trajectory

This directory is the frozen record of the human-in-the-loop program iteration on `place_empty_cup`.
Each round has its own folder with the exact program that was run (`policy_v{k}.py`), the run bundle
(`meta.json`, `telemetry.json`, `human_feedback.md`), selected `keyframes/`, and the agent's
`observations.md`. Programs are frozen before the run and are never edited in place afterwards.

## Protocol

- Task requirement and initial state: `agent_workspace/place_empty_cup/` (`TASK.md`, `initial_frame.png`,
  `API.md`, blank `policy_v0.py`). The agent writes one new program version per round in the clean
  workspace (`agent_workspace/place_empty_cup/policy_v{k}.py`); it is copied verbatim into
  `iterations/place_empty_cup/round_0k/` before the test.
- Test: one real RoboTwin 2.0 episode per round on agilex-1 with fresh random placement
  (`seed = k` → RoboTwin `seed = 100000 * (1 + k)`), noisy coarse perception
  (`configs/perceive_noisy.yaml`: 2 cm x-bias, 2 mm jitter, one mid-episode relocation at t = 0.5 s),
  and a live human monitor (`configs/monitor_human_iter.yaml`: 3 cameras, 200 ms virtual latency,
  250 ms sample interval, non-blocking 1000 ms human wait, default Continue).
- Human monitor controls: `Enter` = Complete, `Esc` = Abort, `U` = Unknown, `Space` = Continue.
  With no input within the wait, the verdict defaults to Continue. A key pressed between queries is
  latched for the next query (the GUI shows it).
- After each test the agent reads `telemetry.json`, `meta.json`, `human_feedback.md` and the keyframes,
  diagnoses the failure/success, records observations, and writes the next program version.

## Rounds

| Round | Program | Seed (rw seed) | Arm | Result | Diagnosis / change | Link |
|---|---|---|---|---|---|---|
| 1 | `policy_v1.py` | 1 (200000) | right | pending | from blank template: single locate, constant speeds, monitor stop + lift/place checks | `round_01/` |
