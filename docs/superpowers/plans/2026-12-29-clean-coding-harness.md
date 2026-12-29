# Clean Stateless Coding Harness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a deterministic Python iteration harness with a fresh, stateless, skill-free, anti-leakage per-round coding sandbox (`pi` default, `codex`/`opencode` optional) that works identically in local-Windows+SSH mode (GPT/Gemini subscriptions) and direct-on-`agilex-1` mode (open-source models), with bidirectional project sync and exact per-round token accounting.

**Architecture:** Six small, decoupled modules under `harness/` (plus a cross-platform TypeScript path-guard extension for `pi`): minimal READY observability hooks in `runner.py`, a neutral telemetry index + per-phase raw CSV/JSONL splitter (`telemetry_digest.py`), an isolated temp sandbox builder (`iter_sandbox.py`), pluggable stateless CLI adapters (`agent_backends.py` + `pi_path_guard.ts`), dual-host `LocalTransport` / `SSHTransport` + tar-over-SSH `sync` (`iter_transport.py`), and the resumable `python -m harness.iter_loop` CLI (`iter_loop.py`).

**Tech Stack:** Python 3.10+ (stdlib `subprocess`, `json`, `csv`, `hashlib`, `tarfile`, `tempfile`, `urllib`, `argparse`, `PyYAML`, `pytest`), TypeScript (`harness/pi_path_guard.ts` for `@mariozechner/pi-coding-agent`), OpenSSH (`ssh` / `scp` / `tar` over `ssh`).

**Spec:** [docs/superpowers/specs/2026-12-29-clean-coding-harness-design.md](../specs/2026-12-29-clean-coding-harness-design.md)

## Global Constraints

- Only `agent_workspace/<task>/policy_v*.py`, `agent_workspace/<task>/feedback_profile.md`, and `iterations/<task>/...` may be mutated during iterations; `PolicyContext`, `harness/primitives.py`, and evaluation/scoring semantics in `harness/runner.py` remain unchanged.
- Every agent invocation is strictly stateless (`--no-session` / `--ephemeral`) with ambient skills/extensions/project configs disabled; zero session history persists across rounds.
- Default `pi` backend hard-blocks any file read/write outside `<sandbox>` (and restricts writes to `<sandbox>/out/`); optional `codex` and `opencode` adapters emit a startup warning noting weaker OS read isolation.
- `telemetry_digest.json` is strictly neutral (episode meta, perception records, runner phase summaries, keyframe paths/timestamps + `fallback_frames`, raw CSV/JSONL pointers) — zero pre-computed domain heuristics (`ee_to_anchor_xy_mm`, `recommended_images`).
- Never overwrite already-frozen `iterations/<task>/round_0k/policy_vN.py` snapshots with mismatched SHA-256 without explicit `--force`; never send synthetic GUI inputs; never sync `.git/`, `runs/`, `__pycache__/`, `.pytest_cache/`, `.superpowers/`, or `video_hud.mp4`.
- Default budget is 5 actually executed (`status == "completed"`) rounds; `ready_aborted` and `infra_error` do not consume budget.
- Must remain backward-compatible with existing `iterations/place_empty_cup/round_01` and `round_02` (`awaiting_human_start`).

## Review Focus

1. **Path traversal / symlink escape & Windows/POSIX path handling in `pi_path_guard.ts` and `sync`**: Relative `../legacy_gt/...`, absolute paths, symlinks, and Windows backslash paths must never escape `<sandbox>` or fail tar-over-SSH sync (pinned in Tasks 4 and 5).
2. **Resuming pre-existing `place_empty_cup/round_02` (`awaiting_human_start`)**: A round created before `[runner] READY` or `agent_usage` existed must still be polled, collected, and transitioned cleanly by `SSHTransport` and `iterate` (pinned in Tasks 5 and 6).
3. **Invalid AST or missing agent output files in `propose`**: A broken `out/policy_next.py` or missing `out/observations.md` triggers at most 1 fresh stateless retry with summed token usage; if retry fails, `agent_workspace/` and `iterations/` remain completely untouched (pinned in Task 6).
4. **Collecting while remote run is still active or mismatched**: `collect` must refuse to archive if remote `tmux` is still running without `meta.json` or if `meta.json` fields (`task`, `seed`, `exp_id`, `policy`, `monitor`) disagree with `round.json` (pinned in Task 5).
5. **Untouched `human_feedback.md` template & `ready_aborted` exit-0 runs**: `telemetry_digest.py` must set `has_written_notes=False` on the default template and `True` once notes are added; `collect` must classify `episode_status == "ready_aborted"` as non-executed without consuming the 5-round budget (pinned in Tasks 1, 2, and 6).

---

### Task 1: Runner READY Observability Hooks

**Files:**
- Modify: `harness/runner.py`
- Test: `tests/test_runner_helpers.py`

**Interfaces:**
- Consumes: existing `harness.runner.run_episode` and `HumanFeedbackWindow.wait_for_start`.
- Produces:
  - Flushed stdout marker `[runner] READY exp_id=<exp_id>` printed immediately before `gui.wait_for_start()` when `gui is not None and human_ready_gate`.
  - In `meta.json` (`extra`): `"started": bool(start_ok)` and `"episode_status": "ready_aborted"` when `not start_ok` (otherwise `"ok"` if `error is None` else `"policy_error"`). Existing `success`, `task_success`, `error`, and CLI exit code `0` stay unchanged.

- [ ] **Step 1: Write failing tests in `tests/test_runner_helpers.py`**

Add two tests using monkeypatched `build_task_env`, `RoboTwinDriver`, `TelemetryRecorder`, and a fake `HumanFeedbackWindow` whose `wait_for_start()` returns `False` (and another returning `True`):

```python
def test_run_episode_ready_gate_prints_marker_and_marks_ready_aborted(tmp_path, monkeypatch, capsys):
    # Monkeypatch RoboTwin env/driver/gui so wait_for_start() returns False.
    # Run run_episode(..., backend_override="human", human_ready_gate=True, video=False).
    # Assert "[runner] READY exp_id=test_ready" is in capsys.readouterr().out.
    # Assert meta.json has started is False, episode_status == "ready_aborted",
    # task_success is False, error is None, num_phases == 0.
```

and:

```python
def test_run_episode_ready_gate_started_true_preserves_ok_status(tmp_path, monkeypatch, capsys):
    # Same fake GUI with wait_for_start() returning True and an empty policy.
    # Assert "[runner] READY exp_id=test_ok" is printed, and meta.json has
    # started is True and episode_status == "ok".
```

- [ ] **Step 2: Run new tests to verify they fail**

Run: `pytest tests/test_runner_helpers.py -k ready_gate -v`
Expected: FAIL (`[runner] READY` not printed; `episode_status` is `"ok"` instead of `"ready_aborted"`, `started` key missing).

- [ ] **Step 3: Add minimal observability hooks to `harness/runner.py`**

In `run_episode` (`harness/runner.py`, around lines 236–268):
- Immediately before `start_ok = gui.wait_for_start()`, add `print(f"[runner] READY exp_id={exp_id}", flush=True)`.
- Compute `episode_status = "ready_aborted" if not start_ok else ("ok" if error is None else "policy_error")`.
- Include `"started": bool(start_ok)` and `"episode_status": episode_status` in `extra`.

- [ ] **Step 4: Run full `tests/test_runner_helpers.py` to verify pass**

Run: `pytest tests/test_runner_helpers.py -v`
Expected: PASS (all existing and new tests green).

- [ ] **Step 5: Commit**

```bash
git add -- harness/runner.py tests/test_runner_helpers.py
git commit -m "Emit READY marker and ready_aborted metadata in runner"
```

---

### Task 2: Neutral Telemetry Index & On-Demand Raw Split

**Files:**
- Create: `harness/telemetry_digest.py`
- Test: `tests/test_telemetry_digest.py`

**Interfaces:**
- Consumes: `telemetry.json`, optional `meta.json`, optional `human_feedback.md` inside a round directory.
- Produces:
  - `has_written_human_notes(feedback_text: str) -> bool`
  - `build_telemetry_digest(round_dir: str | Path, *, write_raw: bool = True) -> dict[str, Any]`
  - `write_telemetry_digest(round_dir: str | Path) -> Path` (writes `<round_dir>/telemetry_digest.json` plus `<round_dir>/raw/phase_XX_trajectory.csv` and `<round_dir>/raw/phase_XX_samples.jsonl`)

- [ ] **Step 1: Write failing tests in `tests/test_telemetry_digest.py`**

Include tests covering:
1. `test_write_telemetry_digest_from_real_round01_fixture(tmp_path)`: copy `iterations/place_empty_cup/round_01/{telemetry.json,meta.json,human_feedback.md}` into `tmp_path`, call `write_telemetry_digest(tmp_path)`, assert:
   - `telemetry_digest.json` exists and is `< 10_000` bytes.
   - `meta` has `task == "place_empty_cup"`, `seed == 1`, `exp_id == "iter01_coarse_head_seed1"`, `task_success is False`, `arm == "right"`, `episode_time_s == 9.08`.
   - `perception` has 2 entries (`cup`, `coaster`) with `anchors`, `camera`, `image`.
   - `phases` has 7 entries; phase 7 (`descend_to_place`) has `stopped_by == "abort"`, `keyframe == "keyframes/phase_07_descend_to_place.png"`, `keyframe_events["trigger_sample_time_s"] == 8.84`, `fallback_frames == []`, `trajectory_file == "raw/phase_07_trajectory.csv"`, `trajectory_points > 0`, `samples_file == "raw/phase_07_samples.jsonl"`, `samples_count == 9`.
   - Phase 1 (`approach_target`) has `fallback_frames == ["trigger_sample", "trigger_deliver", "settled"]` (derived strictly from missing `keyframe_events` timestamps).
   - Neutrality check: neither top-level nor any phase dict contains `"ee_to_anchor_xy_mm"`, `"recommended_images"`, or `"sample_to_deliver_disp_mm"`.
   - `raw/phase_07_trajectory.csv` header is `t,x,y,z,speed` and row count equals `trajectory_points`.
   - `raw/phase_07_samples.jsonl` has 9 valid JSON lines.
   - `human_feedback` has `path == "human_feedback.md"` and `has_written_notes is False`.
2. `test_has_written_human_notes_distinguishes_template_vs_notes()`: default template -> `False`; filling any bullet (e.g. `- 其它观察: cup shifted right`) or checking a checkbox (`- [x]`) -> `True`.
3. `test_build_telemetry_digest_handles_empty_phases_and_missing_meta(tmp_path)`: minimal `telemetry.json` with `phases: []`, no `meta.json`, no `human_feedback.md` -> succeeds cleanly without error and skips empty `raw/` files.

- [ ] **Step 2: Run tests to verify failure**

Run: `pytest tests/test_telemetry_digest.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'harness.telemetry_digest'`.

- [ ] **Step 3: Implement `harness/telemetry_digest.py`**

Implement:
- `_KEYFRAME_PANEL_TIME_KEYS = (("phase_start", "phase_start_time_s"), ("trigger_sample", "trigger_sample_time_s"), ("trigger_deliver", "trigger_deliver_time_s"), ("settled", "settled_time_s"))`.
- `_round_pose(pose: Optional[list[float]]) -> Optional[list[float]]` rounding numeric entries to 4 decimals.
- `has_written_human_notes(feedback_text: str) -> bool`: returns `True` if any `[x]`/`[X]` checkbox is ticked, if `Round:` placeholder `___` was replaced by text, or if any bullet/field line after `:` has non-empty content not matching the unmodified default template lines.
- `build_telemetry_digest(round_dir, write_raw=True)`:
  - Loads `telemetry.json`, optional `meta.json`, optional `human_feedback.md`.
  - For each phase, writes `raw/phase_{phase_id:02d}_trajectory.csv` (`t,x,y,z,speed`, rounded to 4–5 decimals) when `trajectory` is non-empty, and `raw/phase_{phase_id:02d}_samples.jsonl` (compact single-line JSON per sample) when `samples` is non-empty.
  - Copies verbatim runner summary boundary fields (`stopped_by`, `elapsed_s`, `brake_overshoot_m`, `num_checks`, `min_prob`, `max_prob`, `oscillation_count`, `unknown_ratio`, `start_pose`, `trigger_pose`, `final_pose`), `keyframe`, `keyframe_events`, `fallback_frames` (panels whose key is absent/None in `keyframe_events` when `keyframe` is present), and raw file pointers (`trajectory_file`, `trajectory_points`, `samples_file`, `samples_count`).
  - Omits `probe_history` and any pre-computed domain heuristics.
- `write_telemetry_digest(round_dir)` writes indented `telemetry_digest.json` and returns its `Path`.

- [ ] **Step 4: Run tests to verify pass**

Run: `pytest tests/test_telemetry_digest.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add -- harness/telemetry_digest.py tests/test_telemetry_digest.py
git commit -m "Add neutral telemetry digest and per-phase raw CSV/JSONL splitter"
```

---

### Task 3: Stateless Per-Round Sandbox Builder

**Files:**
- Create: `harness/iter_sandbox.py`
- Test: `tests/test_iter_sandbox.py`

**Interfaces:**
- Consumes: `harness.telemetry_digest.write_telemetry_digest`, workspace layout (`agent_workspace/<task>/`, `iterations/<task>/round_*/`).
- Produces:
  - `@dataclass class SandboxBundle`: `root: Path`, `out_dir: Path`, `task: str`, `next_round: int`, `needs_observations_for_round: Optional[int]`, `system_prompt: str`, `user_prompt: str`, `history_rounds: list[int]`.
  - `prepare_round_sandbox(repo_root: str | Path, task: str, *, base_dir: Optional[str | Path] = None) -> SandboxBundle`
  - `build_repair_prompt(errors: list[str], *, needs_observations: bool, require_policy: bool) -> str`
  - `cleanup_sandbox(bundle: SandboxBundle) -> None`

- [ ] **Step 1: Write failing tests in `tests/test_iter_sandbox.py`**

Tests to write:
1. `test_prepare_round_sandbox_initial_round_isolates_and_excludes_leaks(tmp_path)`: build a fake repo under `tmp_path / "repo"` containing `legacy_gt/secret.py`, `harness/secret.py`, `agent_workspace/demo_task/{TASK.md,API.md,feedback_profile.md,initial_frame.png,policy_v0.py}`. Call `prepare_round_sandbox(repo, "demo_task", base_dir=tmp_path / "ext")`. Assert:
   - `bundle.root` is outside `repo` (not relative to `repo`).
   - `TASK.md`, `API.md`, `feedback_profile.md`, `initial_frame.png`, `history/policy_v0.py`, and empty `out/` exist in `bundle.root`.
   - No `legacy_gt`, `harness`, `.git`, or `telemetry.json` exists anywhere under `bundle.root`.
   - `bundle.next_round == 1`, `bundle.needs_observations_for_round is None`.
   - `bundle.out_dir == bundle.root / "out"`.
2. `test_prepare_round_sandbox_includes_all_history_without_monolithic_telemetry(tmp_path)`: populate `round_01` (completed, with `policy_v1.py`, `round.json`, `telemetry.json`, `meta.json`, `observations.md`, `keyframes/phase_01.png`, `perception/001.png`) and `round_02` (completed, missing `observations.md`, with `policy_v2.py`, `telemetry.json`). Assert:
   - `bundle.next_round == 3`, `bundle.needs_observations_for_round == 2`, `bundle.history_rounds == [1, 2]`.
   - Both `history/round_01/policy_v1.py` and `history/round_02/policy_v2.py` exist in sandbox.
   - Both rounds have `telemetry_digest.json` and `raw/` inside sandbox, and **neither** has monolithic `telemetry.json` inside sandbox.
   - `keyframes/` and `perception/` exist for both rounds.
   - `bundle.user_prompt` mentions `out/observations.md`, `out/policy_next.py`, and `out/proposal.json`, and does NOT instruct bulk-reading all images.
3. `test_prepare_round_sandbox_ignores_non_completed_rounds_for_observations(tmp_path)`: a `round_01` with `status == "completed"` + `observations.md` and `round_02` with `status == "ready_aborted"` does not set `needs_observations_for_round` to 2.
4. `test_cleanup_sandbox_removes_directory(tmp_path)`: removes `bundle.root` cleanly.

- [ ] **Step 2: Run tests to verify failure**

Run: `pytest tests/test_iter_sandbox.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'harness.iter_sandbox'`.

- [ ] **Step 3: Implement `harness/iter_sandbox.py`**

Implement:
- `prepare_round_sandbox`:
  - Validates `agent_workspace/<task>/TASK.md` and `API.md` exist.
  - Creates temp directory via `tempfile.mkdtemp(prefix=f"rt_sandbox_{task}_", dir=base_dir)` (default `base_dir=None` uses OS temp dir, guaranteeing physical separation from repo and parent `Research/`).
  - Copies `TASK.md`, `API.md`, `feedback_profile.md` (if present), `initial_frame.png` (if present), and `history/policy_v0.py` (if present).
  - Iterates sorted `iterations/<task>/round_*` directories whose `round.json` exists:
    - If `status == "completed"` and `telemetry_digest.json` is missing (or `raw/` is missing) while `telemetry.json` exists, runs `write_telemetry_digest` on a staging copy (or in the source round dir if writable — prefer generating inside the sandbox staging copy from source `telemetry.json` and removing `telemetry.json` afterwards so `prepare_round_sandbox` is read-only on `repo_root`).
    - Copies `policy_v*.py`, `round.json`, `telemetry_digest.json`, `observations.md`, `human_feedback.md`, `keyframes/`, `perception/`, and `raw/` into `sandbox/history/round_XX/`. Never copies `telemetry.json` or `video_hud.mp4`.
  - Sets `needs_observations_for_round` to the highest `status == "completed"` round that lacks `observations.md`, else `None`.
  - Builds concise `system_prompt` (~200–250 words: pure-vision API discipline, evidence boundaries, strict `out/` output contract, autonomous on-demand lookup of `keyframes/` and `raw/`) and `user_prompt` (lists exact files present and exact JSON schema of `out/proposal.json`: `hypothesis`, `target_stage`, `expected_observable`, `seed_mode` in `{"reuse_failed", "next_seed"}`, `no_code_change`).
- `build_repair_prompt(errors, needs_observations, require_policy)` returns a short stateless retry prompt listing only the exact validation/missing-file errors.

- [ ] **Step 4: Run tests to verify pass**

Run: `pytest tests/test_iter_sandbox.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add -- harness/iter_sandbox.py tests/test_iter_sandbox.py
git commit -m "Add isolated stateless per-round sandbox builder"
```

---

### Task 4: Pluggable Stateless Agent Backends & Cross-Platform `pi` Path Guard

**Files:**
- Create: `harness/pi_path_guard.ts`
- Create: `harness/agent_backends.py`
- Test: `tests/test_agent_backends.py`

**Interfaces:**
- Consumes: `SandboxBundle` from `harness.iter_sandbox`.
- Produces:
  - `harness/pi_path_guard.ts`: `pi` extension enforcing `ROBOTWIN_SANDBOX_ROOT` read confinement and `<sandbox>/out/` write/edit confinement (resolving symlinks and cross-platform separators), plus read-only `query_trajectory` tool scoped inside `<sandbox>/history/`.
  - `@dataclass class AgentUsage`: `backend: str`, `model: Optional[str]`, `provider: Optional[str]`, `calls: int`, `input_tokens: int`, `cached_tokens: int`, `output_tokens: int`, `total_tokens: int`, `cost_usd: float`, `duration_s: float`, plus `to_dict()` and `merge(other: AgentUsage) -> AgentUsage`.
  - `@dataclass class AgentRunResult`: `exit_code: int`, `usage: AgentUsage`, `raw_trace: str`, `stderr: str`, `warnings: list[str]`.
  - `parse_usage_from_jsonl(backend: str, raw_stdout: str, *, model: Optional[str] = None, provider: Optional[str] = None, duration_s: float = 0.0) -> AgentUsage`
  - `build_backend_invocation(backend: str, sandbox: SandboxBundle, *, model: Optional[str] = None, provider: Optional[str] = None, prompt_override: Optional[str] = None, extra_env: Optional[dict[str, str]] = None) -> tuple[list[str], dict[str, str], list[str], list[Path]]` (returns `argv, env, warnings, cleanup_paths`)
  - `run_agent_backend(backend: str, sandbox: SandboxBundle, *, model: Optional[str] = None, provider: Optional[str] = None, prompt_override: Optional[str] = None, timeout_s: int = 600, runner: Callable = subprocess.run) -> AgentRunResult`

- [ ] **Step 1: Write failing tests in `tests/test_agent_backends.py`**

Tests to write:
1. `test_build_pi_invocation_enforces_stateless_no_skills_and_path_guard(tmp_path)`: assert `argv` includes `--no-session`, `--no-skills`, `--no-extensions`, `--no-prompt-templates`, `--tools`, `read,write,edit`, `--mode`, `json`, `-e`, path ending with `pi_path_guard.ts`, `-p`, and `env["ROBOTWIN_SANDBOX_ROOT"] == str(sandbox.root.resolve())`, and `warnings == []`.
2. `test_build_codex_and_opencode_invocations_isolate_and_warn(tmp_path)`:
   - For `codex`: assert `--ephemeral`, `--ignore-user-config`, `--ignore-rules`, `-c`, `skills.bundled.enabled=false`, `--sandbox`, `workspace-write`, `--skip-git-repo-check`, `--cd`, `--json`, and non-empty `warnings` noting weaker host read isolation.
   - For `opencode`: assert `OPENCODE_DISABLE_PROJECT_CONFIG == "true"`, `OPENCODE_DISABLE_CLAUDE_CODE_SKILLS == "true"`, `OPENCODE_DISABLE_DEFAULT_PLUGINS == "true"`, isolated temp `OPENCODE_CONFIG_DIR` & `OPENCODE_CONFIG` JSON denying `bash`/`skill`/`webfetch`/`external_directory`, `--format`, `json`, and non-empty `warnings`.
3. `test_parse_usage_from_jsonl_supports_pi_codex_and_opencode()`: feed realistic multi-line JSONL fixtures (including noise/non-JSON lines) for:
   - `pi`: `message_end` / `turn_end` with `usage: {input, output, cacheRead, totalTokens, cost: {total}}`.
   - `codex`: `turn.completed` with `usage: {input_tokens, cached_input_tokens, output_tokens}`.
   - `opencode`: `step_finish` with `tokens: {input, output, cache: {read, write}, total}` and `cost`.
   Assert exact summed `input_tokens`, `cached_tokens`, `output_tokens`, `total_tokens`, `cost_usd`.
4. `test_agent_usage_merge_sums_across_retry()`: verifies `calls == 2` and summed token/cost/duration fields.
5. `test_run_agent_backend_cleans_up_temp_configs_and_returns_trace(tmp_path)`: mock `runner` returning stdout JSONL; verify `opencode` temp config files in `cleanup_paths` are removed after call even if exit code is non-zero.
6. `test_pi_path_guard_extension_blocks_escapes_and_exposes_query_trajectory()`: assert `harness/pi_path_guard.ts` exists and contains `ROBOTWIN_SANDBOX_ROOT`, `realpathSync`, `tool_call`, `out`, and `query_trajectory`; if `node` is available on PATH, run a tiny node verification snippet exercising its exported path-check helper against `../legacy_gt/x.py`, `/etc/passwd`, `C:\Windows\win.ini`, `history/round_01/policy_v1.py` (read allowed, write blocked), and `out/policy_next.py` (write allowed).

- [ ] **Step 2: Run tests to verify failure**

Run: `pytest tests/test_agent_backends.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'harness.agent_backends'`.

- [ ] **Step 3: Implement `harness/pi_path_guard.ts` and `harness/agent_backends.py`**

- In `harness/pi_path_guard.ts`:
  - Export a pure helper `checkSandboxPath(rootDir: string, rawPath: string, mode: "read" | "write"): { allowed: boolean; resolved: string; reason?: string }` using `path.resolve`, `fs.realpathSync` (walking up to nearest existing parent for not-yet-created output files), and normalized relative containment check (handling Windows drive-letter/case differences and rejecting `..` or `path.isAbsolute(rel)`).
  - Default export `pi` extension function hooking `pi.on("tool_call", ...)` to block `read` outside `ROBOTWIN_SANDBOX_ROOT` and block `write`/`edit` outside `<ROBOTWIN_SANDBOX_ROOT>/out`, and registering a read-only `query_trajectory` tool reading `<sandbox>/history/round_XX/raw/phase_YY_trajectory.csv` with `(round, phase_id, t_min?, t_max?, stride?, max_rows=200)`.
- In `harness/agent_backends.py`:
  - Implement `AgentUsage`, `AgentRunResult`, `parse_usage_from_jsonl`, `build_backend_invocation`, and `run_agent_backend` matching the interfaces and flags in Spec §5.3.
  - Validate `backend in {"pi", "codex", "opencode"}` (raise `ValueError` otherwise).

- [ ] **Step 4: Run tests to verify pass**

Run: `pytest tests/test_agent_backends.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add -- harness/pi_path_guard.ts harness/agent_backends.py tests/test_agent_backends.py
git commit -m "Add stateless pi/codex/opencode backends and cross-platform pi path guard"
```

---

### Task 5: Dual-Host Transport & Bidirectional Project Sync

**Files:**
- Create: `harness/iter_transport.py`
- Test: `tests/test_iter_transport.py`

**Interfaces:**
- Consumes: `harness.runner` CLI, `harness.telemetry_digest.write_telemetry_digest`.
- Produces:
  - `@dataclass class RemoteHostConfig`: `host: str = "agilex@agilex-1"`, `remote_root: str = "/home/agilex/robotwin_act_until"`, `conda_env: str = "RoboTwin"`, `perceive_url: str = "http://127.0.0.1:8765/detect"`, `display: str = ":0"`, plus `from_yaml(path)`.
  - `sha256_file(path: Path) -> str`
  - `verify_archive_meta(round_meta: dict[str, Any], run_meta: dict[str, Any]) -> None` (raises `ValueError` on mismatch of `task`, `seed`, `exp_id`, `policy` basename, or `monitor` config name)
  - `class LocalTransport`: `check_perceive_server()`, `ensure_workspace(task, seed=0)`, `launch_round(...) -> dict`, `check_round_status(...) -> str`, `collect_round(...) -> dict`
  - `class SSHTransport`: same interface over `ssh`/`scp`/`tar` (`check_perceive_server`, `ensure_workspace`, `launch_round`, `check_round_status`, `collect_round`), including active-tmux/runner conflict check, SHA-256 verification of uploaded policy, READY log polling with fallback on `initial_frame.png` + live PID for legacy runs like `round_02`, and refusing to archive while tmux is still active without `meta.json`.
  - `sync_project(repo_root: Path, remote: RemoteHostConfig, *, direction: str, scope: str = "all", force: bool = False, runner: Callable = subprocess.run) -> dict[str, Any]` (allowlist tar-over-SSH sync, excluding `.git/`, `runs/`, `__pycache__/`, `.pytest_cache/`, `.superpowers/`, `*.pyc`, `video_hud.mp4`, with frozen `policy_v*.py` SHA-256 conflict protection unless `force=True`).

- [ ] **Step 1: Write failing tests in `tests/test_iter_transport.py`**

Tests to write:
1. `test_verify_archive_meta_accepts_matching_and_rejects_mismatches()`: passes on matching `round_01` fields; raises `ValueError` if `task`, `seed`, `exp_id`, policy filename, or monitor config disagrees.
2. `test_local_transport_collect_archives_bundle_excluding_video_and_builds_digest(tmp_path)`: populate fake `runs/place_empty_cup/exp1/` with `meta.json`, `telemetry.json`, `human_feedback.md`, `initial_frame.png`, `keyframes/phase_01.png`, `perception/001.png`, `video_hud.mp4`. Run `LocalTransport.collect_round(...)`. Assert diagnostic files + `telemetry_digest.json` + `raw/` are in `round_dir`, `video_hud.mp4` is NOT copied into `round_dir`, and returned dict includes `video_path` pointing to `runs/.../video_hud.mp4`.
3. `test_ssh_transport_launch_blocks_on_existing_tmux_or_active_runner(tmp_path)`: mock `ssh` returning active tmux session / runner process -> raises `RuntimeError` without uploading or killing.
4. `test_ssh_transport_launch_uploads_only_policy_verifies_sha256_and_polls_ready(tmp_path)`: mock `ssh`/`scp` sequence: perceive ok, no conflict, upload policy, remote sha256 matches, tmux launch, log contains `[runner] READY exp_id=...` -> returns `status == "awaiting_human_start"` with `tmux`, `log`, `source_run`.
5. `test_ssh_transport_legacy_round02_ready_fallback_and_active_collect_refusal(tmp_path)`: mock remote log with NO `[runner] READY` line (simulating pre-existing `round_02`) where `initial_frame.png` exists and tmux is alive -> `check_round_status` reports `"awaiting_human_start"`, and `collect_round` raises/returns still-running error without corrupting local `round_dir`.
6. `test_sync_project_allowlist_excludes_and_frozen_policy_sha_conflict(tmp_path)`:
   - Verify generated tar archive for `push` (`scope="all"`) contains `harness/x.py`, `agent_workspace/t/policy_v1.py`, `iterations/t/round_01/policy_v1.py` and strictly excludes `.git/`, `runs/`, `__pycache__/`, `.pytest_cache/`, `.superpowers/`, `video_hud.mp4`, and uses POSIX forward-slash member names on Windows.
   - For `pull` (`scope="iterations"`), when an incoming archive contains a frozen `iterations/t/round_01/policy_v1.py` whose SHA-256 differs from local `round_01/policy_v1.py`, assert `sync_project(..., force=False)` raises `RuntimeError` without overwriting local file, whereas `force=True` overwrites it.

- [ ] **Step 2: Run tests to verify failure**

Run: `pytest tests/test_iter_transport.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'harness.iter_transport'`.

- [ ] **Step 3: Implement `harness/iter_transport.py`**

Implement `RemoteHostConfig`, `sha256_file`, `verify_archive_meta`, `LocalTransport`, `SSHTransport`, and `sync_project`:
- Use Python `tarfile` in-memory/temp archive streamed via `subprocess.run(["ssh", host, "tar -xzf - -C <remote_root>"], input=tar_bytes)` for `push` and `ssh host "tar -czf - ..."` parsed locally via `tarfile` (checking every member path for traversal and checking frozen `iterations/*/round_*/policy_v*.py` SHA-256 before extracting!) for `pull`. This eliminates Windows vs Linux `tar`/`rsync` flag discrepancies and enforces safe extraction.
- Always normalize tar archive paths to POSIX `/` with no leading `/` or `..`.

- [ ] **Step 4: Run tests to verify pass**

Run: `pytest tests/test_iter_transport.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add -- harness/iter_transport.py tests/test_iter_transport.py
git commit -m "Add dual-host local/SSH transport and safe tar-over-SSH project sync"
```

---

### Task 6: Resumable Iteration Loop CLI (`harness/iter_loop.py`) & Operator Guide

**Files:**
- Create: `harness/iter_loop.py`
- Create: `docs/CLEAN_HARNESS_USAGE.md`
- Test: `tests/test_iter_loop.py`

**Interfaces:**
- Consumes: `harness.primitives.validate_policy_source`, `harness.telemetry_digest.write_telemetry_digest`, `harness.iter_sandbox.{prepare_round_sandbox, build_repair_prompt, cleanup_sandbox}`, `harness.agent_backends.{run_agent_backend, AgentUsage}`, `harness.iter_transport.{RemoteHostConfig, LocalTransport, SSHTransport, sync_project, sha256_file}`.
- Produces:
  - `python -m harness.iter_loop <subcommand>` (`digest`, `collect`, `propose`, `run-round`, `sync`, `iterate`)
  - Programmatic entry points: `cmd_digest`, `cmd_collect`, `cmd_propose`, `cmd_run_round`, `cmd_sync`, `cmd_iterate`, `run_cli(argv=None) -> int`.

- [ ] **Step 1: Write failing tests in `tests/test_iter_loop.py`**

Tests to write (using mocked agent backend + mocked transport, zero real network or LLM calls):
1. `test_propose_round1_validates_freezes_snapshot_and_records_token_usage(tmp_path)`: fake backend writes valid `out/policy_next.py` and `out/proposal.json`. Assert `agent_workspace/<task>/policy_v1.py` and `iterations/<task>/round_01/policy_v1.py` have identical SHA-256, `round_01/round.json` has `status == "prepared"`, `program == "policy_v1.py"`, `agent_usage.total_tokens > 0`, `agent_trace.jsonl` exists, and `iterations/<task>/README.md` is updated.
2. `test_propose_retries_once_on_ast_error_and_sums_tokens(tmp_path)`: first backend call writes forbidden `import torch`; second (repair) call writes valid policy. Assert backend called twice with fresh stateless calls, `agent_usage.calls == 2`, tokens summed, snapshot frozen cleanly.
3. `test_propose_leaves_workspace_untouched_if_retry_still_fails(tmp_path)`: both calls write invalid Python (or omit `observations.md` when required). Assert `cmd_propose` raises/returns non-zero AND neither `agent_workspace/<task>/policy_v2.py` nor `iterations/<task>/round_02/` is created.
4. `test_propose_no_code_change_reuses_previous_policy_version_and_filename(tmp_path)`: after failed `round_01` (`policy_v1.py`), backend writes `observations.md` and `proposal.json` with `no_code_change: true` (and omits `policy_next.py`). Assert `round_02/policy_v1.py` is frozen with same SHA-256, `round_02/round.json["program"] == "policy_v1.py"`, and `policy_v2.py` is NOT created.
5. `test_iterate_deterministic_unseen_seed_confirmation_spends_zero_llm_tokens(tmp_path)`: `round_01` is `completed` with `success: true`, `seed: 1`, `program: "policy_v1.py"`. Run `cmd_iterate(..., max_rounds=5)`. Assert agent backend is called **0 times**, `round_02` is created with `program == "policy_v1.py"`, `seed == 2`, `is_confirmation is True`, and `transport.launch_round` is called for `round_02`. When `round_02` also completes with `success: true`, next `cmd_iterate` stops immediately with 0 LLM calls.
6. `test_iterate_halts_on_ready_aborted_and_retry_reuses_round_in_place_without_budget_cost(tmp_path)`: `collect` sees `episode_status == "ready_aborted"` -> sets `round_01/round.json["status"] = "ready_aborted"`. `cmd_iterate` halts without calling backend or relaunching. Calling `cmd_run_round(..., round_num=1, retry=True)` keeps `round_01/policy_v1.py` intact, appends previous attempt to `failed_attempts`, mints `exp_id` with `_r2` suffix, and relaunches. Verify `executed_rounds` count ignores `ready_aborted`/`infra_error` and stops at 5 `completed` rounds.
7. `test_iterate_resumes_existing_round02_awaiting_human_start(tmp_path)`: replicate the exact `place_empty_cup/round_01` + `round_02` (`awaiting_human_start`, no `agent_usage` key) layout. When transport reports still waiting, `cmd_iterate` stops cleanly without calling backend or re-launching; when transport reports finished, `cmd_iterate` collects `round_02`, builds `telemetry_digest.json`, and advances to `propose` for `round_03`.

- [ ] **Step 2: Run tests to verify failure**

Run: `pytest tests/test_iter_loop.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'harness.iter_loop'`.

- [ ] **Step 3: Implement `harness/iter_loop.py` and `docs/CLEAN_HARNESS_USAGE.md`**

- Implement `harness/iter_loop.py`:
  - Helpers for scanning `iterations/<task>/round_*/round.json`, computing `executed_rounds` (`status == "completed"`), finding max existing `policy_vN.py` version, generating deterministic `exp_id` (and `_r2`/`_r3` retry suffixes), and updating the Markdown table in `iterations/<task>/README.md` cleanly.
  - `cmd_digest`, `cmd_collect`, `cmd_propose`, `cmd_run_round`, `cmd_sync`, `cmd_iterate`, and `argparse` CLI `run_cli` + `if __name__ == "__main__": sys.exit(run_cli())`.
  - Ensure `cmd_propose` writes to `agent_workspace/` and `iterations/` **only after** all required outputs pass validation (atomic commit of round artifacts).
- Write concise `docs/CLEAN_HARNESS_USAGE.md` covering:
  - Installing & authenticating `pi` on Windows (GPT/Gemini subscriptions) and on `agilex-1` (open-source / local OpenAI-compatible providers).
  - Running `--exec-mode ssh` from Windows (including resuming `place_empty_cup` `round_02`).
  - Running `--exec-mode local` directly on `agilex-1`.
  - Bidirectional `sync` (`push` / `pull`) workflow and `codex` / `opencode` optional flags.

- [ ] **Step 4: Run full test suite**

Run: `pytest -q tests`
Expected: ALL existing tests (117+) and all new tests PASS with 0 failures.

- [ ] **Step 5: Commit**

```bash
git add -- harness/iter_loop.py docs/CLEAN_HARNESS_USAGE.md tests/test_iter_loop.py
git commit -m "Add resumable clean iteration loop CLI and usage documentation"
```

---

## Verification Checklist (Post-Implementation)

- Run `pytest -q tests` -> 100% pass.
- Smoke-test `python -m harness.iter_loop digest --task place_empty_cup --round 1` on a temp copy of `round_01` -> verify `telemetry_digest.json` (~2–4 KB) and `raw/phase_07_trajectory.csv` are generated cleanly without touching real frozen snapshots.
- Smoke-test `python -m harness.iter_loop --help` and each subcommand's `--help`.
