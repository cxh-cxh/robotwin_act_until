# Clean Stateless Coding Harness Usage Guide

`python -m harness.iter_loop` runs RoboTwin policy iterations with:
- **Zero session history** (`--no-session` / `--ephemeral` every round)
- **Zero unrelated skills/plugins** (temp sandbox outside `Research/.opencode/skills/` + CLI isolation flags)
- **Hard path confinement** on default `pi` backend (`harness/pi_path_guard.ts`, blocking reads outside the sandbox and writes outside `out/`)
- **Neutral telemetry index** (`telemetry_digest.json`, ~2–5 KB) + on-demand per-phase `raw/phase_XX_trajectory.csv` & `samples.jsonl`
- **Dual-host execution**: `--exec-mode ssh` (Windows for GPT/Gemini subscriptions -> `agilex-1`) and `--exec-mode local` (direct on `agilex-1` for open-source models)

---

## 1. Installing & Authenticating `pi`

### On local Windows (for GPT / Gemini subscriptions)
```powershell
npm install -g @mariozechner/pi-coding-agent
pi
# Inside pi TUI, run /login to connect your ChatGPT Plus/Pro or Gemini/Google subscription, then /quit
```

### On `agilex-1` (for open-source / local OpenAI-compatible models)
```bash
npm install -g @mariozechner/pi-coding-agent
# Configure your local/OSS provider in ~/.pi/agent/models.json or environment variables (e.g. OPENAI_API_KEY / baseUrl)
```

---

## 2. Syncing the Project Between Windows and `agilex-1`

From Windows (`C:\Users\cxh17\Documents\Research\robotwin_act_until`):

```powershell
# Push updated harness/code to agilex-1 (excludes .git, runs, caches, video_hud.mp4)
python -m harness.iter_loop sync --direction push --scope code

# Pull iteration records from agilex-1 (protects frozen policy_vN.py SHA-256)
python -m harness.iter_loop sync --direction pull --scope iterations
```

---

## 3. Running Iterations from Windows (GPT / Gemini via `--exec-mode ssh`)

### Resume existing `place_empty_cup` (`round_02`, currently `awaiting_human_start`)
1. Complete or cancel the human GUI episode on `agilex-1` (`robotwin_iter02_coarse_head`).
2. Run:
   ```powershell
   python -m harness.iter_loop iterate --task place_empty_cup --backend pi --exec-mode ssh
   ```
   This automatically collects `round_02`, generates `telemetry_digest.json` + `raw/`, runs a fresh stateless `pi` sandbox to diagnose `round_02` and write `policy_v3.py`, validates AST, freezes `round_03`, uploads only `policy_v3.py`, and launches `tmux` until `[runner] READY`.

### Step-by-step commands (optional)
```powershell
# Generate neutral digest + raw/ CSV/JSONL for round 1
python -m harness.iter_loop digest --task place_empty_cup --round 1

# Collect a finished round from agilex-1
python -m harness.iter_loop collect --task place_empty_cup --round 2 --exec-mode ssh

# Propose & freeze next round without launching RoboTwin yet
python -m harness.iter_loop propose --task place_empty_cup --backend pi --provider openai-codex --model gpt-5

# Launch a frozen round (or retry a ready_aborted/infra_error round in-place)
python -m harness.iter_loop run-round --task place_empty_cup --round 3 --exec-mode ssh
python -m harness.iter_loop run-round --task place_empty_cup --round 3 --exec-mode ssh --retry
```

---

## 4. Running Directly on `agilex-1` (Open-Source Models via `--exec-mode local`)

```bash
cd /home/agilex/robotwin_act_until
source ~/miniconda3/etc/profile.d/conda.sh
conda activate RoboTwin
export DISPLAY=:0 ROBOTWIN_VIEWER=0

python -m harness.iter_loop iterate --task place_empty_cup --backend pi --model <oss-model> --exec-mode local
```

---

## 5. Optional Secondary Backends (`codex` / `opencode`)

```powershell
python -m harness.iter_loop propose --task place_empty_cup --backend codex
python -m harness.iter_loop propose --task place_empty_cup --backend opencode --model openai/gpt-5
```
> Note: `codex` (`--sandbox workspace-write`) and `opencode` do not provide an OS-level host read chroot; use the default `pi` backend for strict blind anti-leakage benchmark runs.
