"""Isolated stateless per-round coding sandbox builder.

Materializes a temporary directory physically outside the repository containing:
  - TASK.md, API.md, feedback_profile.md, initial_frame.png
  - history/policy_v0.py and history/round_XX/ (frozen policies, round.json,
    neutral telemetry_digest.json, on-demand raw/ CSV/JSONL, observations.md,
    human_feedback.md, keyframes/, perception/)
  - out/ (the sole writable output directory for the stateless agent)

Monolithic telemetry.json, legacy_gt/, harness/, services/, configs/, and .git/
are never copied into the sandbox.
"""
from __future__ import annotations

import json
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .telemetry_digest import write_telemetry_digest

_ROUND_DIR_RE = re.compile(r"^round_(\d+)$")


@dataclass
class SandboxBundle:
    root: Path
    out_dir: Path
    task: str
    next_round: int
    needs_observations_for_round: Optional[int]
    system_prompt: str
    user_prompt: str
    history_rounds: list[int]


def _copy_if_exists(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def _copy_dir_if_exists(src: Path, dst: Path) -> bool:
    if not src.is_dir():
        return False
    shutil.copytree(src, dst, dirs_exist_ok=True)
    return True


def _build_system_prompt() -> str:
    return (
        "You are a stateless robot-policy coding agent working inside an isolated sandbox.\n"
        "Rules:\n"
        "1. Read ONLY files inside this workspace. Write ONLY inside `out/`.\n"
        "2. Follow `API.md` strictly: pure-vision `PolicyContext` only, no forbidden imports/calls, "
        "no private `_` attribute access, top-level `def run_policy(ctx: PolicyContext, task_info: dict) -> None`.\n"
        "3. Evidence discipline: separate machine facts from human notes; never cite `fallback_frames` "
        "as trigger evidence; never infer human keypresses from default Continue/Unknown; do not fabricate observations.\n"
        "4. Token discipline: read `telemetry_digest.json` first, then autonomously open only the specific "
        "`keyframes/*.png`, `perception/*.png`, or `raw/phase_XX_trajectory.csv` / `raw/phase_XX_samples.jsonl` "
        "slices needed to diagnose the run.\n"
        "5. Propose one targeted, testable change per round grounded in observed evidence and preserve passing phases.\n"
    )


def _build_user_prompt(
    task: str,
    next_round: int,
    history_rounds: list[int],
    needs_observations_for_round: Optional[int],
) -> str:
    lines = [
        f"Task: `{task}` | Target round: `round_{next_round:02d}`.",
        "",
        "Workspace files:",
        "- `TASK.md`, `API.md`, `feedback_profile.md`, `initial_frame.png`",
        "- `history/policy_v0.py`",
    ]
    if history_rounds:
        round_list = ", ".join(f"`history/round_{r:02d}/`" for r in history_rounds)
        lines.append(
            f"- Historical rounds: {round_list} "
            "(each contains frozen `policy_v*.py`, `round.json`, `telemetry_digest.json`, "
            "`observations.md` if written, `human_feedback.md`, `keyframes/`, `perception/`, and on-demand `raw/` CSV/JSONL)."
        )
    else:
        lines.append("- No completed rounds yet. Inspect `TASK.md`, `API.md`, `initial_frame.png`, and `history/policy_v0.py`.")

    lines.append("")
    lines.append("Required outputs in `out/`:")
    if needs_observations_for_round is not None:
        lines.append(
            f"1. `out/observations.md`: concise diagnosis for `round_{needs_observations_for_round:02d}` covering "
            "(a) what was observed (citing concrete phases/files), (b) which next change it supports, "
            "and (c) what remains uncertain."
        )
    lines.append(
        "2. `out/policy_next.py`: complete next Python policy passing `API.md` static gate "
        "(omit only if `no_code_change` is `true` in `out/proposal.json`)."
    )
    lines.append(
        "3. `out/proposal.json`: valid JSON object with keys:\n"
        '   `{"hypothesis": "...", "target_stage": "...", "expected_observable": "...", '
        '"seed_mode": "reuse_failed" | "next_seed", "no_code_change": false}`'
    )
    lines.append(
        "4. `out/feedback_profile.md` (optional): write only if you observed new channel-level monitor behavior "
        "(latency/visibility/occlusion), never task-specific coordinates."
    )
    lines.append("")
    lines.append("Inspect all historical code and digests/observations; open only the keyframes and `raw/` slices you need.")
    return "\n".join(lines) + "\n"


def prepare_round_sandbox(
    repo_root: str | Path,
    task: str,
    *,
    base_dir: Optional[str | Path] = None,
) -> SandboxBundle:
    """Create an isolated temporary sandbox for one stateless coding-agent invocation."""
    repo = Path(repo_root).resolve()
    ws_dir = repo / "agent_workspace" / task
    if not (ws_dir / "TASK.md").exists() or not (ws_dir / "API.md").exists():
        raise FileNotFoundError(f"Clean workspace missing TASK.md or API.md under {ws_dir}")

    parent = str(Path(base_dir).resolve()) if base_dir is not None else None
    sandbox_root = Path(tempfile.mkdtemp(prefix=f"rt_sandbox_{task}_", dir=parent)).resolve()
    out_dir = sandbox_root / "out"
    history_dir = sandbox_root / "history"
    out_dir.mkdir(parents=True, exist_ok=True)
    history_dir.mkdir(parents=True, exist_ok=True)

    for fname in ("TASK.md", "API.md", "feedback_profile.md", "initial_frame.png"):
        _copy_if_exists(ws_dir / fname, sandbox_root / fname)
    _copy_if_exists(ws_dir / "policy_v0.py", history_dir / "policy_v0.py")

    iter_dir = repo / "iterations" / task
    round_entries: list[tuple[int, Path]] = []
    if iter_dir.is_dir():
        for child in iter_dir.iterdir():
            if not child.is_dir():
                continue
            m = _ROUND_DIR_RE.match(child.name)
            if m and (child / "round.json").exists():
                round_entries.append((int(m.group(1)), child))
    round_entries.sort(key=lambda item: item[0])

    history_rounds: list[int] = []
    needs_observations_for_round: Optional[int] = None
    max_round_num = 0

    for rnum, src_round in round_entries:
        max_round_num = max(max_round_num, rnum)
        rmeta = json.loads((src_round / "round.json").read_text(encoding="utf-8"))
        status = str(rmeta.get("status", ""))
        dst_round = history_dir / src_round.name
        dst_round.mkdir(parents=True, exist_ok=True)

        for policy_file in sorted(src_round.glob("policy_v*.py")):
            shutil.copy2(policy_file, dst_round / policy_file.name)
        for fname in ("round.json", "observations.md", "human_feedback.md"):
            _copy_if_exists(src_round / fname, dst_round / fname)
        _copy_dir_if_exists(src_round / "keyframes", dst_round / "keyframes")
        _copy_dir_if_exists(src_round / "perception", dst_round / "perception")

        # Provide neutral telemetry_digest.json + raw/ without keeping monolithic telemetry.json
        if (src_round / "telemetry_digest.json").exists():
            shutil.copy2(src_round / "telemetry_digest.json", dst_round / "telemetry_digest.json")
            _copy_dir_if_exists(src_round / "raw", dst_round / "raw")
        elif (src_round / "telemetry.json").exists():
            # Stage telemetry.json temporarily inside sandbox copy to build digest/raw read-only w.r.t. repo
            tmp_tel = dst_round / "telemetry.json"
            shutil.copy2(src_round / "telemetry.json", tmp_tel)
            tmp_meta = dst_round / "meta.json"
            copied_meta = _copy_if_exists(src_round / "meta.json", tmp_meta)
            try:
                write_telemetry_digest(dst_round)
            finally:
                tmp_tel.unlink(missing_ok=True)
                if copied_meta:
                    tmp_meta.unlink(missing_ok=True)

        history_rounds.append(rnum)
        if status == "completed" and not (src_round / "observations.md").exists():
            needs_observations_for_round = rnum

    next_round = max_round_num + 1
    return SandboxBundle(
        root=sandbox_root,
        out_dir=out_dir,
        task=task,
        next_round=next_round,
        needs_observations_for_round=needs_observations_for_round,
        system_prompt=_build_system_prompt(),
        user_prompt=_build_user_prompt(task, next_round, history_rounds, needs_observations_for_round),
        history_rounds=history_rounds,
    )


def build_repair_prompt(
    errors: list[str],
    *,
    needs_observations: bool,
    require_policy: bool,
) -> str:
    """Build a minimal stateless repair prompt listing only exact validation/missing-file errors."""
    bullet_lines = "\n".join(f"- {e}" for e in errors)
    targets = ["`out/proposal.json`"]
    if require_policy:
        targets.append("`out/policy_next.py`")
    if needs_observations:
        targets.append("`out/observations.md`")
    return (
        "Your previous outputs in `out/` failed validation:\n"
        f"{bullet_lines}\n\n"
        f"Fix only the affected file(s) ({', '.join(targets)}) inside `out/` so they satisfy `API.md` and the output contract."
    )


def cleanup_sandbox(bundle: SandboxBundle) -> None:
    """Remove a temporary sandbox directory."""
    if bundle.root.exists():
        shutil.rmtree(bundle.root, ignore_errors=True)
