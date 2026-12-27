# Legacy GT-based pilot artifacts (not usable by the vision-only runner)

These files belong to the earlier simulator-ground-truth pilot (where `ctx.locate()` returned
`env.choose_grasp_pose(...)` / functional-point anchors with optional synthetic bias). They are kept for
history only:

- `reference_policies/place_empty_cup/*.py` — operator-only G0/G1/G2/G3 policies written against
  `ctx.locate(...)`. The current runner instantiates the vision-only `PolicyContext` (no `locate`), so
  these programs are not runnable anymore.
- `demos/human_act_until_policy.py` — the old partial-task interactive demo using `ctx.locate("cup")`.

Legacy unit tests that exercise motion/monitor primitives with truth-based anchors use
`harness.primitives.LegacyGTContext` directly; the agent workspace and runner never instantiate it.
