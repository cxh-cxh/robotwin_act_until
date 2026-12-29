# Clean Stateless Coding Harness Design (`robotwin_act_until`)

Date: 2026-12-29
Status: Draft (pending user approval)

## 1. Intent & Why

Running policy iterations for `place_empty_cup` through interactive OpenCode sessions consumed excessive tokens for four compounding reasons:

1. **Unrelated skill injection**: Parent directory `C:\Users\cxh17\Documents\Research\.opencode\skills\` holds ~88 unrelated ARIS skills that leak into the agent context.
2. **Session history snowballing**: Keeping one multi-turn session across coding, SSH/tmux ops, archiving, and visual inspection replays all prior tool outputs and ~10 PNG images on every subsequent LLM call.
3. **Oversized raw telemetry**: Each episode's `telemetry.json` is ~393 KB (~21,766 lines) due to dense per-step trajectories.
4. **LLM-driven mechanical ops**: Validation, SHA-256 freezing, file sync, `perceive_server` checks, `tmux` launches, and artifact retrieval currently consume many LLM tool turns.

At the same time, frontier subscription plans (GPT / Gemini) cannot be called via raw API keys and must run through mainstream coding agent CLIs from the **local Windows machine**, while open-source models can run directly on the **remote RoboTwin host (`agilex-1`)**.

This design introduces a deterministic Python iteration harness that isolates the coding agent into a **fresh, stateless, skill-free, anti-leakage sandbox per round**, handles all mechanical/remote operations in deterministic Python (zero LLM tokens spent on SSH/sync/telemetry parsing), and works identically in both local-Windows+SSH mode and direct-on-`agilex-1` mode.

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **Zero session history**: Every agent invocation starts a fresh stateless run with no conversation history loaded or persisted.
- **Zero unrelated skills/plugins**: Ambient parent `.opencode/skills/`, `.agents/skills/`, global skills, extensions, and MCP servers are strictly disabled.
- **Full historical code & result visibility**: In round *k*, the agent sees all previous frozen policy versions (`policy_v0.py` .. `policy_v{k-1}.py`) and all prior round results (`round.json`, `observations.md`, `human_feedback.md`, compressed `telemetry_digest.json`, plus keyframe/perception images).
- **Hard anti-leakage boundary**: The agent physically cannot read `legacy_gt/`, `harness/`, `services/`, or raw simulator truth.
- **Token efficiency & accounting**: Split the monolithic 393 KB `telemetry.json` into a neutral ~2–3 KB index (`telemetry_digest.json`: episode meta, perception records, runner phase summaries, and keyframe paths/timestamps — no hand-engineered diagnostic hints) plus compact per-phase raw files (`raw/phase_XX_trajectory.csv` and `raw/phase_XX_samples.jsonl`) so the coding agent autonomously inspects only the keyframes, phases, and trajectory slices it actually needs; record exact per-round `input_tokens`, `cached_tokens`, `output_tokens`, `total_tokens`, and `cost` in `round.json`.
- **Dual-host execution & clean sync**:
  - `--exec-mode ssh` (Windows host running GPT/Gemini subscription CLIs -> deterministic SSH/scp to `agilex-1`).
  - `--exec-mode local` (running directly on `agilex-1` for open-source/local models, with no Tailscale/SSH hop).
  - Explicit `sync` subcommand to keep repo code, `agent_workspace/`, and `iterations/` cleanly synchronized between Windows and `agilex-1`.
- **Backward compatibility**: Works seamlessly with existing `iterations/place_empty_cup/round_01` (completed) and `round_02` (`awaiting_human_start`) without altering `PolicyContext`, `harness/primitives.py`, or evaluation/scoring semantics in `harness/runner.py`. Two minimal, non-semantic observability additions to `harness/runner.py` are allowed (printing a `[runner] READY` line before `wait_for_start()` and recording `episode_status: "ready_aborted"` / `started: false` in `meta.json` when the human cancels at READY), while keeping all existing `meta.json` keys backward-compatible.

### Non-Goals
- Replacing RoboTwin's existing human-in-the-loop GUI monitor (`harness/gui_monitor.py`) or automating human GUI keypresses.
- Modifying `PolicyContext` perception/motion APIs or `validate_policy_source` static-gate rules.
- Supporting unattended multi-round execution without human GUI monitoring (the loop always pauses cleanly at human-interaction boundaries).

### Anti-Goals (Failure even if it technically runs)
- Any leakage of `legacy_gt/`, `harness/` internals, or ambient ARIS/user skills into the agent context (hard-enforced in the default `pi` backend; optional secondary backends must explicitly warn when weaker OS read-isolation applies).
- Any hidden session persistence or `--continue` reuse across rounds.
- Silently overwriting an already-frozen `iterations/<task>/round_0k/policy_vN.py` snapshot or launching a duplicate RoboTwin run over an active session.
- Uploading `.git/`, local `runs/`, or caches to `agilex-1`, or pulling multi-MB `video_hud.mp4` automatically into local `iterations/`.

## 3. Constraints

- **Subscription-plan CLI requirement**: Frontier GPT/Gemini plans must be invoked via mainstream coding agent CLIs (default: `pi`; optional: `codex`, `opencode`), not raw REST API keys.
- **Read-only experiment surface**: Only `agent_workspace/<task>/policy_v*.py`, `agent_workspace/<task>/feedback_profile.md`, and `iterations/<task>/...` may be modified during iterations.
- **Remote host environment (`agilex-1`)**:
  - SSH target default: `agilex@agilex-1`, project path `/home/agilex/robotwin_act_until`, RoboTwin `/home/agilex/RoboTwin`.
  - Simulation conda env: `RoboTwin`, `DISPLAY=:0 ROBOTWIN_VIEWER=0`.
  - GroundingDINO perception server: `127.0.0.1:8765/detect` (checked, never blindly killed/replaced).
  - Default configs: `configs/perceive_vision.yaml` + `configs/monitor_human_head_only.yaml`.
- **Human monitor protocol**: Never send synthetic keypresses to the GUI or fabricate human feedback.
- **Iteration budget**: Default maximum of 5 actually executed rounds (infra errors or READY-aborted runs do not consume budget).

## 4. Approaches Considered

1. **Approach A — Deterministic Python Orchestrator + Headless Stateless Per-Round Sandbox (Selected)**
   - Outer Python modules handle telemetry compression, temp sandbox assembly, AST validation, snapshot freezing, remote/local RoboTwin execution, artifact archiving, and bidirectional sync.
   - Mainstream agent CLI (`pi` default, `codex` / `opencode` optional) is invoked once per round in a clean temporary sandbox outside the repo, outputting only diagnosis + next policy, then exiting immediately.
   - *Trade-off*: Small upfront investment in Python orchestration + CLI adapters; cuts per-round tokens by ~10x, eliminates skill/history leakage, unifies accounting across GPT/Gemini/OSS, and eliminates LLM-driven SSH turns.

2. **Approach B — Clean Interactive TUI Launcher + Deterministic Ops Subcommands**
   - Keep manual interactive agent sessions inside a clean temp directory, paired with `collect`/`launch` helper scripts.
   - *Trade-off*: Preserves ad-hoc conversational steering, but relies on human discipline to close sessions every round and still incurs multi-turn exploratory token bloat and inconsistent token accounting.

3. **Approach C — Minimal OpenCode Isolation Wrapper Only**
   - Disable parent `.opencode/skills/` via env vars while keeping the existing prompt-driven workflow.
   - *Trade-off*: Fastest to set up, but leaves 393 KB `telemetry.json`, 10-PNG replays, and ~15 SSH tool turns untouched.

**Why Approach A**: It directly addresses all four token drains while preserving subscription-plan CLI compatibility and dual-host (Windows for GPT/Gemini, `agilex-1` for OSS) execution under one reproducible experimental protocol.

## 5. Architecture & Component Design

All new modules live under `harness/` (plus a small TypeScript path-guard file for `pi`) without altering existing runner or policy API behavior.

### 5.1 Neutral Telemetry Index & On-Demand Raw Split (`harness/telemetry_digest.py`)
Splits the monolithic `telemetry.json` (~393 KB, 21,766 indented lines) into a **neutral, lightweight index** (`telemetry_digest.json`, ~2–3 KB) plus **compact per-phase raw files** under `raw/`, without injecting hand-engineered diagnostic heuristics (such as pre-computed anchor residuals or cherry-picked image recommendations) so the coding agent decides for itself which keyframes and trajectory/sample points to inspect:

- **`telemetry_digest.json` (neutral index, ~2–3 KB)**:
  - **Episode metadata**: `task`, `seed`, `robotwin_seed`, `exp_id`, `policy`, `monitor` config summary, `task_success` (`meta.json`'s `success`), `episode_status` / `error`, `episode_time_s`, `arm`.
  - **Perception records**: For each call in `telemetry.perception`: `query`, `camera`, `sim_time_s`, `table_z`, `image` (relative path), detections (`label`, `score`, `bbox_xyxy`), resolved `anchors` (`label`, `center`, `top_z`, `bottom_z`, `bbox_size`, `confidence`, `on_border`, `valid_depth_ratio`), and `error`.
  - **Per-phase index** (verbatim runner summary + file/timestamp pointers only):
    - `phase_id`, `phase_name`, `kind`, `until`, `abort_if`, `start_time_s`, `stopped_by`, `elapsed_s`, `brake_overshoot_m`, `num_checks`, `min_prob`, `max_prob`, `oscillation_count`, `unknown_ratio`.
    - Runner-recorded boundary poses (`start_pose`, `trigger_pose`, `final_pose`, rounded to 4 decimals).
    - Keyframe metadata: relative path `keyframes/phase_XX_<name>.png`, `keyframe_events` timestamps (`phase_start_time_s`, `trigger_sample_time_s`, `trigger_deliver_time_s`, `settled_time_s`), and explicit `fallback_frames` list (so the agent knows which panels are fallback frames).
    - On-demand raw pointers: `trajectory_file` (`raw/phase_XX_trajectory.csv`), `trajectory_points` (row count), `samples_file` (`raw/phase_XX_samples.jsonl`, if non-empty), `samples_count`.
  - **Human feedback**: Relative path `human_feedback.md` and `has_written_notes` flag (distinguishing empty template from operator notes).
- **Per-phase compact raw files (`raw/`)**:
  - `raw/phase_XX_trajectory.csv`: compact `t,x,y,z,speed` (1 line per tick, ~100–400 lines per phase instead of 21,766 lines of indented JSON).
  - `raw/phase_XX_samples.jsonl`: one JSON object per line for each monitor sample in that phase (omitting the redundant top-level `probe_history`).
- **On-demand lookup by the agent**:
  - Works across **all** backends (`pi`, `codex`, `opencode`): the agent reads `telemetry_digest.json` first, then autonomously opens whichever `keyframes/*.png`, `perception/*.png`, or line range of `raw/phase_XX_trajectory.csv` / `raw/phase_XX_samples.jsonl` it needs via standard `read` (`offset`/`limit`).
  - For `pi`, `harness/pi_path_guard.ts` can additionally expose one minimal read-only helper tool `query_trajectory(round, phase_id, t_min?, t_max?, stride?)` scoped strictly inside `<sandbox>` so time-window queries take a single tiny tool call instead of paging CSV lines.

### 5.2 Stateless Per-Round Sandbox (`harness/iter_sandbox.py`)
Creates a fresh temporary directory per invocation (via `tempfile.mkdtemp(prefix="rt_sandbox_")`, strictly outside `C:\Users\cxh17\Documents\Research` and outside `/home/agilex/robotwin_act_until`):

```text
<sandbox>/
├── TASK.md
├── API.md
├── feedback_profile.md
├── initial_frame.png
├── history/
│   ├── policy_v0.py
│   ├── round_01/
│   │   ├── policy_v1.py
│   │   ├── round.json
│   │   ├── telemetry_digest.json   # neutral index (phase summaries + keyframe paths/timestamps + raw pointers)
│   │   ├── observations.md
│   │   ├── human_feedback.md
│   │   ├── keyframes/              # all phase keyframes; agent chooses which to inspect
│   │   ├── perception/
│   │   └── raw/                    # on-demand compact per-phase CSV/JSONL (trajectory & samples)
│   │       ├── phase_01_trajectory.csv
│   │       └── ...
│   └── round_02/
│       └── ...
└── out/                      # writable target directory for this invocation
    ├── observations.md       # required when latest completed round lacks observations
    ├── feedback_profile.md   # optional updated channel notes
    ├── policy_next.py        # required unless proposal.json sets no_code_change=true
    └── proposal.json         # structured metadata: hypothesis, target_stage, expected_observable, seed_mode ("reuse_failed" | "next_seed"), no_code_change (bool)
```

Key isolation rules:
- Monolithic raw `telemetry.json` (~393 KB indented) is **not** copied into `<sandbox>`; instead, each round gets `telemetry_digest.json` (neutral index + keyframe locations) plus on-demand compact per-phase `raw/phase_XX_trajectory.csv` and `raw/phase_XX_samples.jsonl`.
- `legacy_gt/`, `harness/`, `services/`, `configs/`, and `.git/` are never present in `<sandbox>`.
- Prompt discipline:
  - System prompt is minimal (~250 words), defining the role, exact output file contract in `out/`, evidence-boundary rules (distinguish machine facts vs human notes; do not cite fallback frames; do not infer keypresses from default Continue/Unknown), and API constraints.
  - User prompt lists the exact files present, tells the agent to review **all** historical `policy_v*.py`, `observations.md`, and `telemetry_digest.json`, and to inspect only the specific keyframes and `raw/` trajectory/sample slices it actually needs to diagnose the failure (without bulk-reading all images or all trajectories).
- On round 1 (no completed rounds yet), `history/` contains only `policy_v0.py`, and the agent only produces `out/policy_next.py` and `out/proposal.json`.

### 5.3 Pluggable Stateless Agent Backends (`harness/agent_backends.py`)
Defines a small `AgentBackend` protocol returning `AgentRunResult(exit_code, usage, raw_trace, stderr)` where `usage` normalizes `{backend, model, input_tokens, cached_tokens, output_tokens, total_tokens, cost_usd, duration_s}`:

1. **`pi` (Primary / Default)**
   - Command:
     ```text
     pi --no-session --no-skills --no-extensions --no-prompt-templates \
        --tools read,write,edit --mode json \
        --system-prompt <system_prompt> \
        -e <abs_path_to_harness/pi_path_guard.ts> \
        [--provider <P>] [--model <M>] \
        -p <user_prompt>
     ```
   - Working directory: `<sandbox>`. Environment variable `ROBOTWIN_SANDBOX_ROOT=<sandbox>` passed to `pi_path_guard.ts`.
   - **Hard path enforcement (`harness/pi_path_guard.ts`)**: A ~25-line TypeScript extension subscribing to `tool_call` events. For `read`, `write`, `edit`, it resolves the requested path against `ROBOTWIN_SANDBOX_ROOT` (`path.resolve` + symlink realpath check) and blocks any path outside `<sandbox>` (and blocks `write`/`edit` outside `<sandbox>/out/`). Works identically on Windows and Linux without requiring `bwrap` or Docker.
   - Parses `pi --mode json` JSONL stream for cumulative token usage and cost.

2. **`codex` (Optional — write-sandboxed, best-effort read isolation)**
   - Command:
     ```text
     codex exec --ephemeral --ignore-user-config --ignore-rules \
       -c skills.bundled.enabled=false \
       --sandbox workspace-write --skip-git-repo-check \
       --cd <sandbox> --json [--model <M>] <combined_prompt>
     ```
   - Uses `-i <img_path>` only when explicitly requested (otherwise Codex inspects chosen images inside `<sandbox>` on demand).
   - Parses `turn.completed.usage` (`input_tokens`, `cached_input_tokens`, `output_tokens`).
   - *Isolation note (our call)*: `codex exec --sandbox workspace-write` restricts writes to `<sandbox>` but does not chroot reads on host OS. The harness logs an explicit warning when `codex` is used, and recommends `pi` (default) for strict blind/anti-leakage benchmark runs.

3. **`opencode` (Optional — best-effort isolation)**
   - Runs with `OPENCODE_DISABLE_PROJECT_CONFIG=true`, `OPENCODE_DISABLE_CLAUDE_CODE_SKILLS=true`, `OPENCODE_DISABLE_DEFAULT_PLUGINS=true`, an empty temp `OPENCODE_CONFIG_DIR`, and a generated temp `OPENCODE_CONFIG` JSON denying `bash`, `skill`, `webfetch`, and external-directory reads (`external_directory: "deny"` where supported by the installed version).
   - Command: `opencode run --format json [--model <M>] <prompt>` with `cwd=<sandbox>`.
   - Parses `step_finish` `tokens` and `cost` events.
   - *Isolation note (our call)*: Treated as an optional convenience adapter with a startup warning if strict blind isolation is required; `pi` remains the enforced default.

4. **AST Validation & Bounded Retry**
   - After the backend exits, `iter_loop` checks that `out/proposal.json` (plus `out/observations.md` when diagnosing a completed round) exists.
   - Policy version decoupling: if `proposal.json["no_code_change"]` is `true`, `out/policy_next.py` is optional and `propose` reuses the previous `policy_vN.py` filename and version verbatim; otherwise `out/policy_next.py` is required, validated via `validate_policy_source`, and saved as `policy_v{max_existing_ver + 1}.py` (independent of `round_0k`).
   - If validation fails or a required file is missing, `iter_loop` runs **at most 1** fresh stateless retry (new `--no-session` call) inside the same sandbox, passing only the exact validation error and asking the agent to fix `out/policy_next.py` (or write the missing file). Token usage from both calls is summed in `round.json`.

### 5.4 Dual-Host Transport & Bidirectional Sync (`harness/iter_transport.py`)
Encapsulates host differences behind one `RunnerTransport` interface:

- **Observability hooks in `harness/runner.py` (our call)**:
  - Print `[runner] READY exp_id=<exp_id>` (flushed to stdout) immediately before `human_window.wait_for_start()` so `SSHTransport` has a deterministic READY signal in the tmux log (with fallback check on `initial_frame.png` + live PID for older runs such as existing `round_02`).
  - When `wait_for_start()` returns `False`, write `episode_status: "ready_aborted"` and `started: false` into `meta.json` (keeping `success: false`, `error: null`, and exit code `0` for backward compatibility) so `collect` unambiguously distinguishes READY-aborted runs from executed episodes without heuristic misclassification.

- **`LocalTransport` (`--exec-mode local`, on `agilex-1`)**:
  - `check_perceive_server()`: HTTP check against `http://127.0.0.1:8765/detect` (or `/health`), returning clear remediation command if down without killing existing processes.
  - `ensure_workspace(task, seed=0)`: if `agent_workspace/<task>/TASK.md` is missing, runs `python -m harness.runner prepare-workspace --task <task> --seed 0` with `ROBOTWIN_CAMERA_MONITOR=0`.
  - `launch_round(...)`: runs `python -m harness.runner run ... --human-ready-gate` directly in the local terminal (with `DISPLAY=:0 ROBOTWIN_VIEWER=0`) or optional `--tmux` session, recording `source_run` and log path in `round.json`.
  - `collect_round(...)`: verifies `runs/<task>/<exp_id>/meta.json` matches `round.json`, copies `meta.json`, `telemetry.json`, `human_feedback.md`, `initial_frame.png`, `keyframes/`, `perception/` into `iterations/<task>/round_0k/` (leaving `video_hud.mp4` in `runs/` and storing its path).

- **`SSHTransport` (`--exec-mode ssh`, on Windows -> `agilex-1`)**:
  - Configurable via CLI flags or optional `configs/remote_host.yaml` (defaults: `host=agilex@agilex-1`, `remote_root=/home/agilex/robotwin_act_until`, `conda_env=RoboTwin`).
  - Uses standard OpenSSH (`ssh` / `scp`, using Windows built-in OpenSSH or `tar` over `ssh` pipe for fast multi-file transfer without requiring `rsync` on Windows).
  - `launch_round(...)`:
    1. Checks remote `perceive_server` health and verifies no existing `tmux` session with the target name or conflicting active `harness.runner` process is occupying `DISPLAY=:0`.
    2. Uploads **only** `agent_workspace/<task>/policy_vN.py` (and `TASK.md`/`API.md`/`initial_frame.png` if newly prepared) + verifies remote SHA-256 matches local frozen snapshot.
    3. Launches `harness.runner run ... --human-ready-gate` inside a named `tmux` session on `agilex-1` logging to `runs/pilot_logs/<exp_id>.log`, polls up to 30 s for `READY` or early error, updates `round.json` (`status: "awaiting_human_start"`, `tmux`, `log`, `source_run`), and prints the exact human prompt.
  - `collect_round(...)`: checks remote `runs/<task>/<exp_id>/meta.json` exists (if tmux is still alive, reports running/waiting state instead of corrupting), pulls only the diagnostic bundle (excluding `video_hud.mp4`) into `iterations/<task>/round_0k/`, verifies `meta.json` fields (`task`, `seed`, `exp_id`, `policy`, `monitor`) match `round.json`.

- **Bidirectional Project Sync (`sync` subcommand)**:
  - `python -m harness.iter_loop sync --direction push|pull [--scope code|iterations|all]`
  - Implemented via `tar` over `ssh` (works natively on Windows PowerShell + Linux `agilex-1` with zero extra tools like `rsync`).
  - Scope allowlist:
    - `code`: `harness/`, `configs/`, `demos/`, `docs/`, `services/`, `tests/`, `pyproject.toml`, `AGENTS.md`
    - `iterations`: `agent_workspace/`, `iterations/`
    - `all`: both
  - Strict exclude list: `.git/`, `runs/`, `__pycache__/`, `.pytest_cache/`, `.superpowers/`, `*.pyc`, `video_hud.mp4`.
  - Safety guard: before overwriting any frozen `iterations/<task>/round_0k/policy_vN.py`, checks SHA-256 and aborts with a clear diff warning unless `--force` is passed.

### 5.5 Orchestrator CLI (`harness/iter_loop.py`)
Single entry point `python -m harness.iter_loop <subcommand>`:

1. **`digest`**: `python -m harness.iter_loop digest --task <task> --round <k>`
   - Generates/refreshes `iterations/<task>/round_0k/telemetry_digest.json`.
2. **`collect`**: `python -m harness.iter_loop collect --task <task> --round <k> --exec-mode local|ssh`
   - Pulls/archives run outputs, verifies `meta.json`, runs `digest`, updates `round.json` (`status: "completed"` or `"infra_error"`, `success`, `error`, `arm`, `episode_time_s`, `num_phases`), updates `iterations/<task>/README.md`.
3. **`propose`**: `python -m harness.iter_loop propose --task <task> --backend pi|codex|opencode [--model <m>] [--provider <p>] [--monitor ...] [--perceive ...] [--seed <s|auto>]`
   - Builds the clean temp sandbox from `agent_workspace/<task>/` + all `iterations/<task>/round_*/`.
   - Runs the stateless backend + AST validation (with at most 1 stateless retry).
   - Writes `observations.md` back to the latest completed round (if it was missing), updates `feedback_profile.md` (if changed), writes `agent_workspace/<task>/policy_v{next}.py`, freezes an immutable copy into `iterations/<task>/round_{next:02d}/`, writes `round.json` (`status: "prepared"`, SHA-256, `hypothesis`, `agent_usage`), saves full raw JSONL trace to `iterations/<task>/round_{next:02d}/agent_trace.jsonl`, and updates `iterations/<task>/README.md`.
4. **`run-round`**: `python -m harness.iter_loop run-round --task <task> --round <k> --exec-mode local|ssh [--retry]`
   - Runs an already-frozen round without rewriting its snapshot or re-invoking the LLM.
   - If the round ended in `ready_aborted` or `infra_error`, `--retry` reuses `round_0k/` and its frozen `policy_vN.py` in-place, appends the prior attempt to `round.json["failed_attempts"]`, mints a new unique `exp_id` suffix (`_r2`, `_r3`, ...) so `runs/<task>/<exp_id>/` never collides, and relaunches without consuming the 5-executed-round budget.
5. **`sync`**: `python -m harness.iter_loop sync --direction push|pull [--scope code|iterations|all]`
6. **`iterate`**: `python -m harness.iter_loop iterate --task <task> --backend ... --exec-mode local|ssh [--max-rounds 5]`
   - Resumable state machine inspecting `iterations/<task>/round_*/round.json` (`executed_rounds` counts only `status == "completed"`):
     - If latest round is `awaiting_human_start` / `running`: checks if remote/local run finished; if finished, calls `collect`; if still waiting on human, reports session & stops cleanly.
     - If latest round is `ready_aborted` or `infra_error`: **halts** with a clear diagnostic message (never auto-relaunching into a broken display or perception server) and prints the exact `run-round --retry` command to resume in-place.
     - If latest round is `completed` and `success == true`:
       - If this policy version has **not yet** been confirmed on an unseen seed and `executed_rounds < max_rounds`: **deterministically** creates confirmation `round_{k+1}` reusing the exact passing `policy_vN.py` filename & SHA-256 on `seed = max_seen_seed + 1` (zero LLM tokens spent), then runs `run-round`.
       - If already confirmed on an unseen seed: prints final summary and stops (without spending extra LLM tokens on a terminal post-mortem; `telemetry_digest.json` + `README.md` are already archived).
     - If `executed_rounds >= max_rounds`: prints final summary and stops without invoking the agent again.
     - If latest round is `completed` and `success == false` (or no rounds exist): calls `propose`, then `run-round`. (In `--exec-mode local`, blocks on `--human-ready-gate` until the user completes the episode and prompts before continuing; in `--exec-mode ssh`, stops cleanly once `READY` appears in `tmux` so the user can operate the GUI on `agilex-1` and re-run `iterate` afterwards.)

### 5.6 `round.json` Schema Extension (Backward Compatible)
Preserves all existing fields in `iterations/place_empty_cup/round_01/round.json` and `round_02/round.json`, adding optional structured fields:
- `agent_usage`: `{backend, model, provider, calls, input_tokens, cached_tokens, output_tokens, total_tokens, cost_usd, duration_s}`
- `digest`: `"telemetry_digest.json"`
- `video_path`: remote/local path to `video_hud.mp4` (not copied into `iterations/`)
- `failed_attempts`: optional list of prior `ready_aborted` / `infra_error` attempts retried in-place (`[{exp_id, status, error, timestamp}]`)
- `is_confirmation`: optional boolean marking deterministic unseen-seed confirmation rounds (zero LLM calls)

## 6. Decisions Made & What Is Left to the Builder

### Decided Here
- Approach A: deterministic Python orchestrator + headless stateless per-round sandbox.
- Primary backend: `pi` with cross-platform `pi_path_guard.ts`; optional backends: `codex` and `opencode`.
- Dual-host transport (`local` on `agilex-1`, `ssh` from Windows -> `agilex-1`) plus tar-over-SSH `sync` helper.
- Agent sees all historical code versions and all historical run results (`telemetry_digest.json` neutral index with keyframe paths/timestamps + on-demand `raw/phase_XX_trajectory.csv` and `raw/phase_XX_samples.jsonl` + all keyframes/perception PNGs), zero session history, zero unrelated skills, and autonomously decides which keyframes and trajectory points to inspect (no pre-computed diagnostic shortcuts).
- Two minimal, non-semantic observability hooks in `harness/runner.py` (`[runner] READY` stdout marker + `episode_status: "ready_aborted"` / `started: false` in `meta.json`) for race-free SSH READY polling and abort classification.
- Hard read+write isolation enforced via `pi_path_guard.ts` on `pi` (default); optional `codex`/`opencode` adapters explicitly warn that OS-level read isolation is weaker than `pi`.
- Deterministic unseen-seed confirmation on first success (reusing passing `policy_vN.py` with zero LLM calls); terminal rounds stop after `collect` + `digest` without extra LLM post-mortem; `ready_aborted`/`infra_error` halts `iterate` and supports `run-round --retry` in-place with a new `exp_id` suffix and `failed_attempts` audit log.
- Token usage and cost recorded per round in `round.json`.

### Left to the Builder
- Exact wording of the compact system/user prompt templates in `harness/iter_sandbox.py`.
- Exact JSONL field-extraction fallbacks for different versions of `pi` / `codex` / `opencode` CLI output (covered by unit tests with sample fixtures).
- Unit tests (`tests/test_telemetry_digest.py`, `tests/test_iter_sandbox.py`, `tests/test_agent_backends.py`, `tests/test_iter_loop.py`) using offline mocks + real `round_01/telemetry.json` regression fixture.
- Concise operator setup doc (`docs/CLEAN_HARNESS_USAGE.md`) covering installing/authenticating `pi` locally on Windows (GPT/Gemini) and on `agilex-1` (open-source models), plus common commands for continuing `place_empty_cup` from `round_02`.
