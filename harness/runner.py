"""Unified CLI evaluation entry: single episode run + 2x2 cross-eval matrix (plan sections 2, 4.3)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import yaml

from .agent_workspace import prepare_workspace
from .monitor_runtime import (
    DelayedMonitorChannel,
    HumanMonitor,
    MonitorConfig,
    OracleVLMProbe,
    SimOracleMonitor,
    VLMMonitor,
)
from .primitives import PolicyContext, PolicyValidationError, load_policy, validate_policy_source
from .tasks import get_adapter
from .telemetry import TelemetryRecorder

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_yaml(path: Any) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}


def parse_named_paths(items: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"expected NAME=PATH, got {item!r}")
        name, path = item.split("=", 1)
        if not name.strip() or not path.strip():
            raise ValueError(f"expected NAME=PATH, got {item!r}")
        out[name.strip()] = path.strip()
    return out


def aggregate_cell(policy_name: str, monitor_name: str, episodes: list[dict]) -> dict:
    n = len(episodes)
    successes = sum(1 for e in episodes if e.get("success"))
    errors = sum(1 for e in episodes if e.get("error"))
    return {
        "policy": policy_name,
        "monitor": monitor_name,
        "n": n,
        "successes": successes,
        "success_rate": (successes / n) if n else 0.0,
        "policy_errors": errors,
        "per_seed": {str(e.get("seed")): bool(e.get("success")) for e in episodes},
        "episodes": [
            {
                "seed": e.get("seed"),
                "success": bool(e.get("success")),
                "error": e.get("error"),
                "exp_id": e.get("exp_id"),
                "out_dir": str(e.get("out_dir")),
                "episode_time_s": e.get("episode_time_s"),
            }
            for e in episodes
        ],
    }


def format_matrix_table(summary: dict) -> str:
    policies = list(summary.get("policies", []))
    monitors = list(summary.get("monitors", []))
    cells = summary.get("cells", {})
    width = max([len("policy \\ monitor")] + [len(p) for p in policies]) + 2
    header = "policy \\ monitor".ljust(width) + " | " + " | ".join(m.center(max(len(m), 10)) for m in monitors)
    lines = [header, "-" * len(header)]
    for pol in policies:
        row = [pol.ljust(width)]
        for mon in monitors:
            cell = cells.get(f"{pol}::{mon}", {})
            rate = 100.0 * float(cell.get("success_rate", 0.0))
            text = f"{rate:.0f}% ({cell.get('successes', 0)}/{cell.get('n', 0)})"
            row.append(text.center(max(len(mon), 10)))
        lines.append(" | ".join(row))
    return "\n".join(lines)


def make_backend(monitor_cfg: MonitorConfig, driver: Any, seed: int, human_input_fn: Any = None, *, human_window=None):
    backend_name = str(monitor_cfg.backend or "vlm").lower()
    extra = monitor_cfg.extra or {}
    if backend_name == "sim_oracle":
        return SimOracleMonitor(
            monitor_cfg,
            evaluate_fn=driver.evaluate_condition,
            visibility_fn=driver.visibility,
            blind_spot=bool(extra.get("blind_spot", True)),
            noise_std=float(extra.get("oracle_noise_std", 0.0)),
            seed=seed,
        )
    if backend_name == "vlm":
        probe = OracleVLMProbe(
            evaluate_fn=driver.evaluate_condition,
            visibility_fn=driver.visibility,
            seed=seed,
            logit_noise=float(monitor_cfg.noise_std),
        )
        return VLMMonitor(monitor_cfg, probe)
    if backend_name == "human":
        if human_window is not None:
            return HumanMonitor(
                monitor_cfg, human_window.wait_for_decision,
                milestone_input_fn=human_window.wait_for_decision, clear_pending=human_window.clear_pending,
            )
        return HumanMonitor(monitor_cfg, input_fn=human_input_fn)
    raise ValueError(f"unknown monitor backend: {monitor_cfg.backend!r}")


def _display_path(path: Any) -> str:
    try:
        return str(Path(path).resolve().relative_to(PROJECT_ROOT))
    except Exception:
        return str(path)


def run_episode(
    task: str,
    policy_path: str,
    monitor_path: str,
    perceive_path: Optional[str] = None,
    seed: int = 0,
    exp_id: Optional[str] = None,
    runs_root: Optional[str] = None,
    video: bool = True,
    backend_override: Optional[str] = None,
    task_config: str = "demo_clean",
    robotwin_root: Optional[str] = None,
    strict: bool = False,
    verbose: bool = True,
    human_ready_gate: bool = False,
) -> dict:
    """Run one episode on the RoboTwin 2.0 host and write the full diagnostic bundle."""
    from .robotwin_driver import RoboTwinDriver
    from .robotwin_env import build_task_env

    policy_path = str(Path(policy_path).resolve())
    monitor_path = str(Path(monitor_path).resolve())
    perceive_path = str(Path(perceive_path).resolve()) if perceive_path else None
    runs_root_path = Path(runs_root) if runs_root else PROJECT_ROOT / "runs"

    validate_policy_source(policy_path)
    monitor_cfg = MonitorConfig.from_yaml(monitor_path)
    if backend_override:
        monitor_cfg = replace(monitor_cfg, backend=backend_override)
    backend_name = str(monitor_cfg.backend or "vlm").lower()
    if backend_name != "human":
        raise ValueError(
            "vision-only runner requires a real visual/human monitor (backend: human); "
            "ground-truth oracle monitor backends are disabled so the policy cannot read simulator state"
        )
    perceive_cfg = load_yaml(perceive_path) if perceive_path else {}

    adapter = get_adapter(task)
    if not getattr(adapter, "single_arm_ready", True) and verbose:
        print(f"[runner] warning: task {task!r} is not single-arm ready; policy may not be able to finish it")

    exp_id = exp_id or f"{Path(policy_path).stem}__{monitor_cfg.name}__seed{seed}"
    out_dir = runs_root_path / task / exp_id
    meta = {
        "task": task,
        "seed": seed,
        "exp_id": exp_id,
        "policy": _display_path(policy_path),
        "policy_version": Path(policy_path).stem,
        "backend": "robotwin",
        "monitor_config_path": _display_path(monitor_path),
        "perceive_config_path": _display_path(perceive_path) if perceive_path else None,
        "robotwin_seed": 100000 * (1 + int(seed)),
        "task_config": task_config,
        "perception": "rgbd_vision_only",
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    robotwin_seed = 100000 * (1 + int(seed))
    if verbose:
        print(f"[runner] setup {task} seed={seed} (robotwin_seed={robotwin_seed}) perception=rgbd_vision arm=policy-selected ...")
    gui = None
    prev_camera_monitor = os.environ.get("ROBOTWIN_CAMERA_MONITOR")
    if backend_name == "human":
        # disable RoboTwin's own 3-camera window; the merged 3-camera + feedback window is installed below
        os.environ["ROBOTWIN_CAMERA_MONITOR"] = "0"
    try:
        env, _ = build_task_env(task, robotwin_seed, config_name=task_config, root=robotwin_root)
    finally:
        if backend_name == "human":
            if prev_camera_monitor is None:
                os.environ.pop("ROBOTWIN_CAMERA_MONITOR", None)
            else:
                os.environ["ROBOTWIN_CAMERA_MONITOR"] = prev_camera_monitor
    driver = RoboTwinDriver(env, adapter, perceive_cfg=perceive_cfg, seed=seed, vision_only=True)
    recorder = TelemetryRecorder(str(out_dir), meta=meta, monitor_cfg=monitor_cfg, video=video)
    try:
        # save the episode's initial head-camera RGB frame for the iteration record (camera data only)
        from PIL import Image

        head_rgb = driver.render_frames().get("head_camera")
        if head_rgb is not None:
            Image.fromarray(head_rgb.astype("uint8")).save(out_dir / "initial_frame.png")
    except Exception:
        pass
    if backend_name == "human":
        from .gui_monitor import HumanFeedbackWindow

        human_timeout_ms = float((monitor_cfg.extra or {}).get("human_timeout_ms", monitor_cfg.sample_interval_ms))
        gui = HumanFeedbackWindow(
            visible_cameras=monitor_cfg.cameras,
            latency_ms=monitor_cfg.latency_ms,
            decision_timeout_s=human_timeout_ms / 1000.0,
        )
        env._camera_monitor = gui  # receives the live 3-camera frames from _refresh_camera_monitor()
        env._monitor_captured = False
        driver.render_frames()  # prime the 3-camera window with the initial frames
    backend = make_backend(monitor_cfg, driver, seed, human_window=gui)
    channel = DelayedMonitorChannel(backend, monitor_cfg)
    ctx = PolicyContext(driver, channel, recorder, perceive_cfg=perceive_cfg)
    task_info = driver.get_task_info()
    module = load_policy(policy_path)

    error: Optional[str] = None
    success = False
    start_ok = True
    gui_init_failed = False
    if gui is not None and human_ready_gate:
        if not getattr(gui, "alive", True):
            gui_init_failed = True
            start_ok = False
            error = f"HumanFeedbackWindow init failed: {getattr(gui, '_init_error', 'GUI not alive')}"
        else:
            print(f"[runner] READY exp_id={exp_id}", flush=True)
            start_ok = gui.wait_for_start()
    try:
        if start_ok:
            module.run_policy(ctx, task_info)
            success = bool(driver.task_success())
    except Exception as exc:  # keep artifacts even when a policy crashes
        error = f"{type(exc).__name__}: {exc}"
        if verbose:
            traceback.print_exc()
        success = False
        if strict:
            recorder.finish(success=False, extra={"started": bool(start_ok), "episode_status": "policy_error", "error": error})
            driver.close()
            if gui is not None:
                gui.close()
            raise
    final_ee = None
    if driver.arm is not None:
        final_ee = driver.get_ee_pose().to_list()
    if gui_init_failed:
        episode_status = "infra_error"
    elif not start_ok:
        episode_status = "ready_aborted"
    else:
        episode_status = "ok" if error is None else "policy_error"
    extra = {
        "started": bool(start_ok),
        "episode_status": episode_status,
        "error": error,
        "arm": driver.arm,
        "episode_time_s": round(float(driver.now), 4),
        "task_success": bool(success),
        "perturbation_log": driver.perturbation_log,
        "final_ee_pose": final_ee,
    }
    recorder.finish(success=success, extra=extra)
    driver.close()
    if gui is not None:
        gui.close()
    summary = {
        "task": task,
        "exp_id": exp_id,
        "policy": meta["policy_version"],
        "monitor": monitor_cfg.name,
        "seed": seed,
        "arm": driver.arm,
        "success": bool(success),
        "error": error,
        "out_dir": str(out_dir),
        "episode_time_s": extra["episode_time_s"],
        "num_phases": len(recorder.phases),
    }
    if verbose:
        print("[runner] " + json.dumps(summary, ensure_ascii=False))
    return summary


def run_matrix(
    task: str,
    policies: dict[str, str],
    monitors: dict[str, str],
    seeds: list[int],
    perceive_path: Optional[str] = None,
    runs_root: Optional[str] = None,
    video: bool = True,
    tag: Optional[str] = None,
    task_config: str = "demo_clean",
    backend_override: Optional[str] = None,
    robotwin_root: Optional[str] = None,
    verbose: bool = True,
) -> dict:
    runs_root_path = Path(runs_root).resolve() if runs_root else PROJECT_ROOT / "runs"
    tag = tag or datetime.now().strftime("%Y%m%d_%H%M%S")
    policies = {k: str(Path(v).resolve()) for k, v in policies.items()}
    monitors = {k: str(Path(v).resolve()) for k, v in monitors.items()}
    perceive_path = str(Path(perceive_path).resolve()) if perceive_path else None
    cells: dict[str, dict] = {}
    for pol_name, pol_path in policies.items():
        for mon_name, mon_path in monitors.items():
            episodes = []
            for seed in seeds:
                exp_id = f"{pol_name}__{mon_name}__seed{seed}"
                summary = run_episode(
                    task=task,
                    policy_path=pol_path,
                    monitor_path=mon_path,
                    perceive_path=perceive_path,
                    seed=seed,
                    exp_id=exp_id,
                    runs_root=str(runs_root_path),
                    video=video,
                    backend_override=backend_override,
                    task_config=task_config,
                    robotwin_root=robotwin_root,
                    verbose=verbose,
                )
                episodes.append(summary)
            cells[f"{pol_name}::{mon_name}"] = aggregate_cell(pol_name, mon_name, episodes)
    summary = {
        "task": task,
        "tag": tag,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "seeds": list(seeds),
        "policies": list(policies),
        "monitors": list(monitors),
        "policy_paths": {k: _display_path(v) for k, v in policies.items()},
        "monitor_paths": {k: _display_path(v) for k, v in monitors.items()},
        "perceive_config_path": _display_path(perceive_path) if perceive_path else None,
        "cells": cells,
    }
    out_path = runs_root_path / task / f"matrix_{tag}_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    summary["summary_path"] = str(out_path)
    if verbose:
        print(format_matrix_table(summary))
        print(f"[runner] matrix summary -> {out_path}")
    return summary


def run_cli(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="harness.runner", description="RoboTwin act_until harness CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="run one episode")
    p_run.add_argument("--task", required=True)
    p_run.add_argument("--policy", required=True)
    p_run.add_argument("--monitor", required=True)
    p_run.add_argument("--perceive", default=None)
    p_run.add_argument("--seed", type=int, default=0)
    p_run.add_argument("--exp-id", default=None)
    p_run.add_argument("--runs-root", default=None)
    p_run.add_argument("--no-video", action="store_true")
    p_run.add_argument("--backend", default=None, choices=["sim_oracle", "vlm", "human"])
    p_run.add_argument("--task-config", default="demo_clean")
    p_run.add_argument("--robotwin-root", default=None)
    p_run.add_argument("--human-ready-gate", action="store_true",
                       help="human backend: wait for Enter/click on the GUI window before starting the episode")

    p_matrix = sub.add_parser("matrix", help="run a cross-eval matrix (e.g. 2x2 policy x monitor)")
    p_matrix.add_argument("--task", required=True)
    p_matrix.add_argument("--policy", action="append", required=True, help="NAME=PATH (repeat for each policy)")
    p_matrix.add_argument("--monitor", action="append", required=True, help="NAME=PATH (repeat for each monitor)")
    p_matrix.add_argument("--seeds", default="0", help="comma separated seed indices")
    p_matrix.add_argument("--perceive", default=None)
    p_matrix.add_argument("--runs-root", default=None)
    p_matrix.add_argument("--no-video", action="store_true")
    p_matrix.add_argument("--tag", default=None)
    p_matrix.add_argument("--backend", default=None, choices=["sim_oracle", "vlm", "human"])
    p_matrix.add_argument("--task-config", default="demo_clean")
    p_matrix.add_argument("--robotwin-root", default=None)

    p_val = sub.add_parser("validate", help="AST-gate a policy file")
    p_val.add_argument("--policy", required=True)

    p_ws = sub.add_parser("prepare-workspace", help="materialize the clean coding-agent workspace (TASK.md, initial_frame.png, API.md, policy_v0.py)")
    p_ws.add_argument("--task", required=True)
    p_ws.add_argument("--seed", type=int, default=0)
    p_ws.add_argument("--out-root", default=None)
    p_ws.add_argument("--task-config", default="demo_clean")
    p_ws.add_argument("--robotwin-root", default=None)

    args = parser.parse_args(argv)

    if args.cmd == "prepare-workspace":
        info = prepare_workspace(
            task_name=args.task,
            seed=args.seed,
            out_root=args.out_root,
            task_config=args.task_config,
            robotwin_root=args.robotwin_root,
        )
        print(json.dumps(info, ensure_ascii=False))
        return 0

    if args.cmd == "validate":
        try:
            validate_policy_source(args.policy)
        except PolicyValidationError as exc:
            print(f"INVALID: {exc}")
            return 1
        print(f"OK: {args.policy}")
        return 0

    if args.cmd == "run":
        summary = run_episode(
            task=args.task,
            policy_path=args.policy,
            monitor_path=args.monitor,
            perceive_path=args.perceive,
            seed=args.seed,
            exp_id=args.exp_id,
            runs_root=args.runs_root,
            video=not args.no_video,
            backend_override=args.backend,
            task_config=args.task_config,
            robotwin_root=args.robotwin_root,
            human_ready_gate=bool(getattr(args, "human_ready_gate", False)),
        )
        return 0 if summary.get("error") is None else 1

    if args.cmd == "matrix":
        try:
            policies = parse_named_paths(args.policy)
            monitors = parse_named_paths(args.monitor)
        except ValueError as exc:
            print(f"error: {exc}")
            return 2
        seeds = [int(s) for s in str(args.seeds).split(",") if s.strip()]
        summary = run_matrix(
            task=args.task,
            policies=policies,
            monitors=monitors,
            seeds=seeds,
            perceive_path=args.perceive,
            runs_root=args.runs_root,
            video=not args.no_video,
            tag=args.tag,
            task_config=args.task_config,
            backend_override=args.backend,
            robotwin_root=args.robotwin_root,
        )
        errors = sum(cell.get("policy_errors", 0) for cell in summary["cells"].values())
        return 0 if errors == 0 else 1
    return 2


def main() -> None:
    sys.exit(run_cli())


if __name__ == "__main__":
    main()
