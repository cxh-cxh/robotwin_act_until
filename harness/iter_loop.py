"""Resumable stateless coding-agent iteration loop CLI (`python -m harness.iter_loop`).

Subcommands:
  digest     Build/refresh neutral telemetry_digest.json + raw/ CSV/JSONL for a round.
  collect    Archive episode artifacts (local or SSH), verify meta.json, build digest.
  propose    Run one stateless coding-agent invocation in an isolated temp sandbox,
             validate AST (max 1 stateless retry), freeze policy snapshot + token usage.
  run-round  Execute a frozen round locally or via SSH tmux (supports --retry in-place).
  sync       Bidirectional allowlist tar-over-SSH sync between local Windows and agilex-1.
  iterate    Resumable state machine chaining collect -> propose -> run-round up to budget.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

from .agent_backends import SUPPORTED_BACKENDS, run_agent_backend
from .iter_sandbox import build_repair_prompt, cleanup_sandbox, prepare_round_sandbox
from .iter_transport import (
    LocalTransport,
    RemoteHostConfig,
    SSHTransport,
    sha256_file,
    sync_project,
)
from .primitives import PolicyValidationError, validate_policy_source
from .telemetry_digest import write_telemetry_digest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MONITOR = "configs/monitor_human_head_only.yaml"
DEFAULT_PERCEIVE = "configs/perceive_vision.yaml"

_ROUND_DIR_RE = re.compile(r"^round_(\d+)$")
_POLICY_VER_RE = re.compile(r"^policy_v(\d+)\.py$")
_RETRY_SUFFIX_RE = re.compile(r"^(.*?)(?:_r(\d+))?$")


def _load_rounds(repo_root: Path, task: str) -> list[tuple[int, Path, dict[str, Any]]]:
    iter_dir = repo_root / "iterations" / task
    if not iter_dir.is_dir():
        return []
    out: list[tuple[int, Path, dict[str, Any]]] = []
    for child in iter_dir.iterdir():
        if not child.is_dir():
            continue
        m = _ROUND_DIR_RE.match(child.name)
        rjson = child / "round.json"
        if m and rjson.exists():
            out.append((int(m.group(1)), child, json.loads(rjson.read_text(encoding="utf-8"))))
    out.sort(key=lambda item: item[0])
    return out


def _max_policy_version(repo_root: Path, task: str, rounds: list[tuple[int, Path, dict[str, Any]]]) -> int:
    max_v = 0
    ws_dir = repo_root / "agent_workspace" / task
    if ws_dir.is_dir():
        for p in ws_dir.glob("policy_v*.py"):
            m = _POLICY_VER_RE.match(p.name)
            if m:
                max_v = max(max_v, int(m.group(1)))
    for _, _, rmeta in rounds:
        prog = str(rmeta.get("program", ""))
        m = _POLICY_VER_RE.match(prog)
        if m:
            max_v = max(max_v, int(m.group(1)))
    return max_v


def _executed_rounds(rounds: list[tuple[int, Path, dict[str, Any]]]) -> list[tuple[int, Path, dict[str, Any]]]:
    return [r for r in rounds if r[2].get("status") == "completed"]


def _bump_retry_exp_id(exp_id: str) -> str:
    m = _RETRY_SUFFIX_RE.match(exp_id)
    if not m:
        return f"{exp_id}_r2"
    base, num = m.group(1), m.group(2)
    next_n = (int(num) + 1) if num else 2
    return f"{base}_r{next_n}"


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _update_readme(repo_root: Path, task: str) -> Path:
    iter_dir = repo_root / "iterations" / task
    iter_dir.mkdir(parents=True, exist_ok=True)
    readme = iter_dir / "README.md"
    rounds = _load_rounds(repo_root, task)

    table_lines = [
        "| Round | Program | Seed (rw seed) | Arm | Result | Tokens | Diagnosis / change | Link |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for rnum, rdir, rmeta in rounds:
        prog = rmeta.get("program", "-")
        seed = rmeta.get("seed", "-")
        rw_seed = rmeta.get("robotwin_seed", 100000 * (1 + int(seed)) if isinstance(seed, int) else "-")
        arm = rmeta.get("arm") or "pending"
        status = rmeta.get("status", "unknown")
        if status == "completed":
            res_str = "success" if rmeta.get("success") else "failed"
        else:
            res_str = status
        usage = rmeta.get("agent_usage") or {}
        tok_str = str(usage.get("total_tokens", "-")) if usage else ("0 (confirm)" if rmeta.get("is_confirmation") else "-")
        hyp = str(rmeta.get("hypothesis") or "-").replace("|", "/").replace("\n", " ")[:120]
        link_file = f"round_{rnum:02d}/observations.md" if (rdir / "observations.md").exists() else f"round_{rnum:02d}/round.json"
        link_label = "Observation" if link_file.endswith("observations.md") else "Run record"
        table_lines.append(
            f"| {rnum} | `{prog}` | {seed} ({rw_seed}) | {arm} | {res_str} | {tok_str} | {hyp} | [{link_label}]({link_file}) |"
        )
    table_block = "## Rounds\n\n" + "\n".join(table_lines) + "\n"

    if readme.exists():
        content = readme.read_text(encoding="utf-8")
        if "## Rounds" in content:
            prefix = content.split("## Rounds", 1)[0].rstrip() + "\n\n"
            readme.write_text(prefix + table_block, encoding="utf-8")
            return readme

    header = (
        f"# {task} — pure-vision program iteration trajectory\n\n"
        f"Managed by `python -m harness.iter_loop`. Frozen snapshots live under `round_0k/`.\n\n"
    )
    readme.write_text(header + table_block, encoding="utf-8")
    return readme


def _validate_sandbox_outputs(
    out_dir: Path,
    *,
    needs_observations: bool,
    has_prior_round: bool,
    exit_code: int = 0,
) -> tuple[list[str], Optional[dict[str, Any]], bool]:
    errors: list[str] = []
    proposal: Optional[dict[str, Any]] = None
    no_code_change = False

    if exit_code != 0:
        errors.append(f"Agent CLI exited with non-zero exit code {exit_code}.")

    prop_path = out_dir / "proposal.json"
    if not prop_path.exists():
        errors.append("Missing required `out/proposal.json`.")
    else:
        try:
            proposal = json.loads(prop_path.read_text(encoding="utf-8"))
            if not isinstance(proposal, dict):
                errors.append("`out/proposal.json` must be a JSON object.")
                proposal = None
            else:
                raw_ncc = proposal.get("no_code_change", False)
                if not isinstance(raw_ncc, bool):
                    errors.append("`no_code_change` in `out/proposal.json` must be a boolean (true/false).")
                else:
                    no_code_change = raw_ncc
                    if no_code_change and not has_prior_round:
                        errors.append("`no_code_change: true` is invalid when no prior round exists.")
                seed_mode = proposal.get("seed_mode", "next_seed")
                if seed_mode not in ("reuse_failed", "next_seed"):
                    errors.append(f"Invalid `seed_mode` in `out/proposal.json`: {seed_mode!r}.")
        except json.JSONDecodeError as exc:
            errors.append(f"Invalid JSON in `out/proposal.json`: {exc}")

    if needs_observations:
        obs_path = out_dir / "observations.md"
        if not obs_path.exists() or not obs_path.read_text(encoding="utf-8").strip():
            errors.append("Missing required non-empty `out/observations.md` for the latest completed round.")

    require_policy = not no_code_change
    if require_policy:
        pol_path = out_dir / "policy_next.py"
        if not pol_path.exists():
            errors.append("Missing required `out/policy_next.py`.")
        else:
            try:
                validate_policy_source(pol_path)
            except PolicyValidationError as exc:
                errors.append(f"AST validation failed for `out/policy_next.py`: {exc}")

    return errors, proposal, require_policy


def _make_transport(
    repo_root: Path,
    exec_mode: str,
    remote: Optional[RemoteHostConfig] = None,
):
    if exec_mode == "local":
        return LocalTransport(repo_root)
    if exec_mode == "ssh":
        return SSHTransport(repo_root, remote or RemoteHostConfig())
    raise ValueError(f"Unsupported exec_mode {exec_mode!r}; expected 'local' or 'ssh'")


def cmd_digest(repo_root: Path, task: str, round_num: int) -> Path:
    round_dir = repo_root / "iterations" / task / f"round_{round_num:02d}"
    if not (round_dir / "telemetry.json").exists():
        raise FileNotFoundError(f"telemetry.json not found in {round_dir}")
    digest_path = write_telemetry_digest(round_dir)
    rjson = round_dir / "round.json"
    if rjson.exists():
        rmeta = json.loads(rjson.read_text(encoding="utf-8"))
        rmeta["digest"] = digest_path.name
        _write_json(rjson, rmeta)
    return digest_path


def cmd_collect(
    repo_root: Path,
    task: str,
    round_num: int,
    *,
    exec_mode: str = "ssh",
    remote: Optional[RemoteHostConfig] = None,
    transport: Any = None,
) -> dict[str, Any]:
    round_dir = repo_root / "iterations" / task / f"round_{round_num:02d}"
    rjson = round_dir / "round.json"
    if not rjson.exists():
        raise FileNotFoundError(f"round.json not found at {rjson}")
    rmeta = json.loads(rjson.read_text(encoding="utf-8"))
    tr = transport if transport is not None else _make_transport(repo_root, exec_mode, remote)

    collected = tr.collect_round(rmeta, round_dir)
    run_meta = collected["meta"]
    ep_status = str(run_meta.get("episode_status") or "ok")
    started = run_meta.get("started")
    if ep_status == "ready_aborted" or started is False:
        rmeta["status"] = "ready_aborted"
    elif ep_status == "infra_error":
        rmeta["status"] = "infra_error"
    else:
        rmeta["status"] = "completed"

    rmeta["success"] = bool(run_meta.get("task_success", run_meta.get("success", False)))
    rmeta["error"] = run_meta.get("error")
    rmeta["arm"] = run_meta.get("arm")
    rmeta["episode_time_s"] = run_meta.get("episode_time_s")
    rmeta["num_phases"] = run_meta.get("num_phases")
    if collected.get("digest"):
        rmeta["digest"] = collected["digest"]
    if collected.get("video_path"):
        rmeta["video_path"] = collected["video_path"]
    if collected.get("source_run"):
        rmeta["source_run"] = collected["source_run"]

    _write_json(rjson, rmeta)
    _update_readme(repo_root, task)
    return rmeta


def cmd_propose(
    repo_root: Path,
    task: str,
    *,
    backend: str = "pi",
    model: Optional[str] = None,
    provider: Optional[str] = None,
    monitor: str = DEFAULT_MONITOR,
    perceive: str = DEFAULT_PERCEIVE,
    seed: Optional[int] = None,
    timeout_s: int = 600,
    backend_runner: Callable[..., Any] = run_agent_backend,
) -> dict[str, Any]:
    rounds = _load_rounds(repo_root, task)
    sandbox = prepare_round_sandbox(repo_root, task)
    traces: list[str] = []
    try:
        res1 = backend_runner(backend, sandbox, model=model, provider=provider, timeout_s=timeout_s)
        traces.append(res1.raw_trace or "")
        total_usage = res1.usage
        for w in getattr(res1, "warnings", ()):
            print(f"[iter_loop] WARNING: {w}", file=sys.stderr)

        needs_obs = sandbox.needs_observations_for_round is not None
        has_prior = bool(rounds)
        errors, proposal, require_policy = _validate_sandbox_outputs(
            sandbox.out_dir,
            needs_observations=needs_obs,
            has_prior_round=has_prior,
            exit_code=int(res1.exit_code),
        )
        if errors:
            repair_prompt = build_repair_prompt(
                errors, needs_observations=needs_obs, require_policy=require_policy
            )
            res2 = backend_runner(
                backend,
                sandbox,
                model=model,
                provider=provider,
                prompt_override=repair_prompt,
                timeout_s=timeout_s,
            )
            traces.append(res2.raw_trace or "")
            total_usage = total_usage.merge(res2.usage)
            errors, proposal, require_policy = _validate_sandbox_outputs(
                sandbox.out_dir,
                needs_observations=needs_obs,
                has_prior_round=has_prior,
                exit_code=int(res2.exit_code),
            )

        if errors or proposal is None:
            raise RuntimeError("Agent output failed validation after retry:\n" + "\n".join(errors))

        # Resolve all source paths BEFORE mutating agent_workspace/ or iterations/
        ws_dir = repo_root / "agent_workspace" / task
        iter_dir = repo_root / "iterations" / task
        next_round = sandbox.next_round
        no_code_change = bool(proposal.get("no_code_change", False))
        src_pol: Optional[Path] = None
        if no_code_change:
            prev_round_dir, prev_meta = rounds[-1][1], rounds[-1][2]
            program_name = str(prev_meta["program"])
            src_pol = prev_round_dir / program_name
            if not src_pol.exists():
                src_pol = ws_dir / program_name
            if not src_pol.exists():
                raise RuntimeError(f"Previous policy {program_name!r} not found for no_code_change replay.")
        else:
            next_ver = _max_policy_version(repo_root, task, rounds) + 1
            program_name = f"policy_v{next_ver}.py"

        next_round_dir = iter_dir / f"round_{next_round:02d}"
        next_round_dir.mkdir(parents=True, exist_ok=True)

        if sandbox.needs_observations_for_round is not None:
            obs_src = sandbox.out_dir / "observations.md"
            obs_dst = iter_dir / f"round_{sandbox.needs_observations_for_round:02d}" / "observations.md"
            shutil.copy2(obs_src, obs_dst)

        fb_src = sandbox.out_dir / "feedback_profile.md"
        if fb_src.exists() and fb_src.read_text(encoding="utf-8").strip():
            shutil.copy2(fb_src, ws_dir / "feedback_profile.md")

        if no_code_change and src_pol is not None:
            shutil.copy2(src_pol, next_round_dir / program_name)
            ws_pol = ws_dir / program_name
            if not ws_pol.exists():
                shutil.copy2(src_pol, ws_pol)
        else:
            shutil.copy2(sandbox.out_dir / "policy_next.py", ws_dir / program_name)
            shutil.copy2(sandbox.out_dir / "policy_next.py", next_round_dir / program_name)

        frozen_pol = next_round_dir / program_name
        program_sha = sha256_file(frozen_pol)

        # Choose seed
        seen_seeds = [int(r[2]["seed"]) for r in rounds if r[2].get("seed") is not None]
        if seed is not None:
            chosen_seed = int(seed)
        elif proposal.get("seed_mode") == "reuse_failed" and rounds:
            chosen_seed = int(rounds[-1][2].get("seed", next_round))
        else:
            chosen_seed = (max(seen_seeds) + 1) if seen_seeds else next_round

        ver_stem = Path(program_name).stem
        exp_id = f"iter{next_round:02d}_{ver_stem}_seed{chosen_seed}"
        rmeta: dict[str, Any] = {
            "task": task,
            "round": next_round,
            "program": program_name,
            "program_sha256": program_sha,
            "seed": chosen_seed,
            "robotwin_seed": 100000 * (1 + chosen_seed),
            "exp_id": exp_id,
            "monitor": monitor,
            "perceive": perceive,
            "status": "prepared",
            "hypothesis": proposal.get("hypothesis"),
            "target_stage": proposal.get("target_stage"),
            "expected_observable": proposal.get("expected_observable"),
            "agent_usage": total_usage.to_dict(),
        }
        _write_json(next_round_dir / "round.json", rmeta)
        (next_round_dir / "agent_trace.jsonl").write_text("\n".join(t for t in traces if t), encoding="utf-8")
        _update_readme(repo_root, task)
        return rmeta
    finally:
        cleanup_sandbox(sandbox)


def cmd_run_round(
    repo_root: Path,
    task: str,
    round_num: int,
    *,
    exec_mode: str = "ssh",
    retry: bool = False,
    remote: Optional[RemoteHostConfig] = None,
    transport: Any = None,
) -> dict[str, Any]:
    round_dir = repo_root / "iterations" / task / f"round_{round_num:02d}"
    rjson = round_dir / "round.json"
    if not rjson.exists():
        raise FileNotFoundError(f"round.json not found at {rjson}")
    rmeta = json.loads(rjson.read_text(encoding="utf-8"))
    status = str(rmeta.get("status", ""))

    if status == "completed":
        raise RuntimeError(f"round_{round_num:02d} is already completed; refusing to overwrite frozen round.")
    if status in ("awaiting_human_start", "running"):
        raise RuntimeError(f"round_{round_num:02d} is already active ({status}); collect or check status instead of relaunching.")
    if status in ("ready_aborted", "infra_error"):
        if not retry:
            raise RuntimeError(
                f"round_{round_num:02d} ended in {status!r}; pass --retry to relaunch in-place with a new exp_id."
            )
        failed = list(rmeta.get("failed_attempts") or [])
        failed.append(
            {
                "exp_id": rmeta.get("exp_id"),
                "status": status,
                "error": rmeta.get("error"),
                "timestamp": datetime.now().isoformat(timespec="seconds"),
            }
        )
        rmeta["failed_attempts"] = failed
        rmeta["exp_id"] = _bump_retry_exp_id(str(rmeta["exp_id"]))

    program_name = str(rmeta["program"])
    frozen_pol = round_dir / program_name
    if not frozen_pol.exists():
        raise FileNotFoundError(f"Frozen policy missing at {frozen_pol}")
    expected_sha = rmeta.get("program_sha256")
    if expected_sha and sha256_file(frozen_pol) != expected_sha:
        raise RuntimeError(f"Frozen policy SHA-256 mismatch for {frozen_pol}")

    ws_pol = repo_root / "agent_workspace" / task / program_name
    ws_pol.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(frozen_pol, ws_pol)
    validate_policy_source(ws_pol)

    tr = transport if transport is not None else _make_transport(repo_root, exec_mode, remote)
    launch_info = tr.launch_round(
        task=task,
        policy_rel=f"agent_workspace/{task}/{program_name}",
        monitor=str(rmeta.get("monitor") or DEFAULT_MONITOR),
        perceive=str(rmeta.get("perceive") or DEFAULT_PERCEIVE),
        seed=int(rmeta["seed"]),
        exp_id=str(rmeta["exp_id"]),
        tmux_name=f"robotwin_{rmeta['exp_id']}",
    )
    rmeta.update({k: v for k, v in launch_info.items() if k != "exit_code"})
    _write_json(rjson, rmeta)
    _update_readme(repo_root, task)
    return rmeta


def _create_confirmation_round(
    repo_root: Path,
    task: str,
    rounds: list[tuple[int, Path, dict[str, Any]]],
    passing_round: tuple[int, Path, dict[str, Any]],
) -> dict[str, Any]:
    _, prev_dir, prev_meta = passing_round
    next_round = rounds[-1][0] + 1
    seen_seeds = [int(r[2]["seed"]) for r in rounds if r[2].get("seed") is not None]
    next_seed = (max(seen_seeds) + 1) if seen_seeds else next_round
    program_name = str(prev_meta["program"])
    ver_stem = Path(program_name).stem

    next_dir = repo_root / "iterations" / task / f"round_{next_round:02d}"
    next_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(prev_dir / program_name, next_dir / program_name)

    rmeta: dict[str, Any] = {
        "task": task,
        "round": next_round,
        "program": program_name,
        "program_sha256": sha256_file(next_dir / program_name),
        "seed": next_seed,
        "robotwin_seed": 100000 * (1 + next_seed),
        "exp_id": f"iter{next_round:02d}_{ver_stem}_seed{next_seed}_confirm",
        "monitor": prev_meta.get("monitor") or DEFAULT_MONITOR,
        "perceive": prev_meta.get("perceive") or DEFAULT_PERCEIVE,
        "status": "prepared",
        "is_confirmation": True,
        "hypothesis": f"Deterministic unseen-seed confirmation of {program_name} on seed {next_seed}.",
    }
    _write_json(next_dir / "round.json", rmeta)
    _update_readme(repo_root, task)
    return rmeta


def cmd_iterate(
    repo_root: Path,
    task: str,
    *,
    backend: str = "pi",
    model: Optional[str] = None,
    provider: Optional[str] = None,
    exec_mode: str = "ssh",
    monitor: str = DEFAULT_MONITOR,
    perceive: str = DEFAULT_PERCEIVE,
    max_rounds: int = 5,
    remote: Optional[RemoteHostConfig] = None,
    transport: Any = None,
    backend_runner: Callable[..., Any] = run_agent_backend,
) -> dict[str, Any]:
    tr = transport if transport is not None else _make_transport(repo_root, exec_mode, remote)
    tr.ensure_workspace(task, seed=0)

    rounds = _load_rounds(repo_root, task)
    if rounds:
        latest_num, _latest_dir, latest_meta = rounds[-1]
        latest_status = str(latest_meta.get("status", ""))

        if latest_status in ("awaiting_human_start", "running", "completed_uncollected"):
            live_status = tr.check_round_status(latest_meta)
            if live_status != "finished":
                return {"action": live_status, "round": latest_num, "exp_id": latest_meta.get("exp_id")}
            latest_meta = cmd_collect(repo_root, task, latest_num, transport=tr)
            rounds = _load_rounds(repo_root, task)
            latest_status = str(latest_meta.get("status", ""))

        if latest_status in ("ready_aborted", "infra_error"):
            return {
                "action": "halted_non_executed",
                "round": latest_num,
                "status": latest_status,
                "hint": f"python -m harness.iter_loop run-round --task {task} --round {latest_num} --exec-mode {exec_mode} --retry",
            }

        if latest_status == "prepared":
            launched = cmd_run_round(repo_root, task, latest_num, exec_mode=exec_mode, transport=tr)
            return {"action": "launched_round", "round": latest_num, "round_meta": launched}

        executed = _executed_rounds(rounds)
        if latest_status == "completed" and latest_meta.get("success"):
            # Check if this program already passed on two distinct seeds
            prog = latest_meta.get("program")
            passing_seeds = {
                int(r[2]["seed"])
                for r in executed
                if r[2].get("program") == prog and r[2].get("success") and r[2].get("seed") is not None
            }
            if len(passing_seeds) >= 2:
                return {"action": "confirmed_success", "round": latest_num, "program": prog, "seeds": sorted(passing_seeds)}
            if len(executed) >= max_rounds:
                return {"action": "budget_reached", "executed_rounds": len(executed), "round": latest_num}
            confirm_meta = _create_confirmation_round(repo_root, task, rounds, rounds[-1])
            launched = cmd_run_round(repo_root, task, confirm_meta["round"], exec_mode=exec_mode, transport=tr)
            return {"action": "launched_confirmation", "round": confirm_meta["round"], "round_meta": launched}

        if len(executed) >= max_rounds:
            return {"action": "budget_reached", "executed_rounds": len(executed), "round": latest_num}

    # No rounds yet, or latest completed round failed and budget remains -> propose + launch
    proposed = cmd_propose(
        repo_root,
        task,
        backend=backend,
        model=model,
        provider=provider,
        monitor=monitor,
        perceive=perceive,
        backend_runner=backend_runner,
    )
    launched = cmd_run_round(repo_root, task, proposed["round"], exec_mode=exec_mode, transport=tr)
    return {"action": "launched_round", "round": proposed["round"], "round_meta": launched}


def cmd_sync(
    repo_root: Path,
    *,
    direction: str,
    scope: str = "all",
    force: bool = False,
    remote: Optional[RemoteHostConfig] = None,
) -> dict[str, Any]:
    return sync_project(repo_root, remote or RemoteHostConfig(), direction=direction, scope=scope, force=force)


def _remote_from_args(args: argparse.Namespace) -> RemoteHostConfig:
    if getattr(args, "remote_config", None):
        cfg = RemoteHostConfig.from_yaml(args.remote_config)
    else:
        cfg = RemoteHostConfig()
    if getattr(args, "host", None):
        cfg.host = args.host
    if getattr(args, "remote_root", None):
        cfg.remote_root = args.remote_root
    return cfg


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m harness.iter_loop", description="Stateless clean coding harness for RoboTwin policy iterations.")
    p.add_argument("--repo-root", default=str(PROJECT_ROOT), help="Path to robotwin_act_until repository root")
    p.add_argument("--remote-config", default=None, help="Optional YAML path for RemoteHostConfig")
    p.add_argument("--host", default=None, help="Override SSH host (default: agilex@agilex-1)")
    p.add_argument("--remote-root", default=None, help="Override remote project path")

    sub = p.add_subparsers(dest="cmd", required=True)

    p_dig = sub.add_parser("digest", help="Generate telemetry_digest.json + raw/ CSV/JSONL for a round")
    p_dig.add_argument("--task", required=True)
    p_dig.add_argument("--round", type=int, required=True)

    p_col = sub.add_parser("collect", help="Archive completed episode outputs and build digest")
    p_col.add_argument("--task", required=True)
    p_col.add_argument("--round", type=int, required=True)
    p_col.add_argument("--exec-mode", choices=("local", "ssh"), default="ssh")

    p_prop = sub.add_parser("propose", help="Run stateless coding agent in isolated sandbox and freeze next round")
    p_prop.add_argument("--task", required=True)
    p_prop.add_argument("--backend", choices=SUPPORTED_BACKENDS, default="pi")
    p_prop.add_argument("--model", default=None)
    p_prop.add_argument("--provider", default=None)
    p_prop.add_argument("--monitor", default=DEFAULT_MONITOR)
    p_prop.add_argument("--perceive", default=DEFAULT_PERCEIVE)
    p_prop.add_argument("--seed", type=int, default=None)
    p_prop.add_argument("--timeout-s", type=int, default=600)

    p_run = sub.add_parser("run-round", help="Execute an already-frozen round locally or over SSH")
    p_run.add_argument("--task", required=True)
    p_run.add_argument("--round", type=int, required=True)
    p_run.add_argument("--exec-mode", choices=("local", "ssh"), default="ssh")
    p_run.add_argument("--retry", action="store_true", help="Retry a ready_aborted/infra_error round in-place")

    p_sync = sub.add_parser("sync", help="Bidirectional allowlist tar-over-SSH sync between Windows and agilex-1")
    p_sync.add_argument("--direction", choices=("push", "pull"), required=True)
    p_sync.add_argument("--scope", choices=("code", "iterations", "all"), default="all")
    p_sync.add_argument("--force", action="store_true", help="Allow overwriting frozen policy snapshots with differing SHA-256")

    p_it = sub.add_parser("iterate", help="Advance the resumable iteration state machine to the next human boundary")
    p_it.add_argument("--task", required=True)
    p_it.add_argument("--backend", choices=SUPPORTED_BACKENDS, default="pi")
    p_it.add_argument("--model", default=None)
    p_it.add_argument("--provider", default=None)
    p_it.add_argument("--exec-mode", choices=("local", "ssh"), default="ssh")
    p_it.add_argument("--monitor", default=DEFAULT_MONITOR)
    p_it.add_argument("--perceive", default=DEFAULT_PERCEIVE)
    p_it.add_argument("--max-rounds", type=int, default=5)
    return p


def run_cli(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 0

    repo = Path(args.repo_root).resolve()
    remote = _remote_from_args(args)

    if args.cmd == "digest":
        out = cmd_digest(repo, args.task, args.round)
        print(json.dumps({"digest": str(out)}, ensure_ascii=False))
        return 0
    if args.cmd == "collect":
        res = cmd_collect(repo, args.task, args.round, exec_mode=args.exec_mode, remote=remote)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "propose":
        res = cmd_propose(
            repo,
            args.task,
            backend=args.backend,
            model=args.model,
            provider=args.provider,
            monitor=args.monitor,
            perceive=args.perceive,
            seed=args.seed,
            timeout_s=args.timeout_s,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "run-round":
        res = cmd_run_round(repo, args.task, args.round, exec_mode=args.exec_mode, retry=args.retry, remote=remote)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "sync":
        res = cmd_sync(repo, direction=args.direction, scope=args.scope, force=args.force, remote=remote)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "iterate":
        res = cmd_iterate(
            repo,
            args.task,
            backend=args.backend,
            model=args.model,
            provider=args.provider,
            exec_mode=args.exec_mode,
            monitor=args.monitor,
            perceive=args.perceive,
            max_rounds=args.max_rounds,
            remote=remote,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    return 2


def main() -> None:
    sys.exit(run_cli())


if __name__ == "__main__":
    main()
