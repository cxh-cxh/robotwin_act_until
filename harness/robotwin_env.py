"""Instantiate a RoboTwin 2.0 task environment (only usable on the RoboTwin host)."""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from typing import Any

DEFAULT_ROBOTWIN_ROOT = "/home/agilex/RoboTwin"


def robotwin_root(root: str | None = None) -> Path:
    return Path(root or os.environ.get("ROBOTWIN_ROOT", DEFAULT_ROBOTWIN_ROOT))


def ensure_robotwin_on_path(root: Path) -> None:
    os.environ.setdefault("DISPLAY", ":0")
    os.environ.setdefault("ROBOTWIN_VIEWER", "0")
    for p in (str(root), str(root / "policy"), str(root / "description" / "utils")):
        if p not in sys.path:
            sys.path.insert(0, p)


def build_args(task_name: str, config_name: str = "demo_clean", root: Path | None = None) -> dict[str, Any]:
    import yaml

    root = root or robotwin_root()
    args = yaml.safe_load(open(root / "task_config" / f"{config_name}.yml", "r", encoding="utf-8"))
    args["task_name"] = task_name
    args["task_config"] = config_name
    args["ckpt_setting"] = "act_until"
    args["eval_mode"] = False
    args["save_freq"] = None

    from envs import CONFIGS_PATH

    emb_cfg = yaml.safe_load(open(Path(CONFIGS_PATH) / "_embodiment_config.yml", "r", encoding="utf-8"))
    emb = args["embodiment"]
    cam_cfg = yaml.safe_load(open(Path(CONFIGS_PATH) / "_camera_config.yml", "r", encoding="utf-8"))
    args["head_camera_h"] = cam_cfg[args["camera"]["head_camera_type"]]["h"]
    args["head_camera_w"] = cam_cfg[args["camera"]["head_camera_type"]]["w"]
    args["left_robot_file"] = emb_cfg[emb[0]]["file_path"]
    args["right_robot_file"] = emb_cfg[emb[0]]["file_path"]
    args["dual_arm_embodied"] = True
    args["left_embodiment_config"] = yaml.safe_load(open(root / args["left_robot_file"] / "config.yml", "r", encoding="utf-8"))
    args["right_embodiment_config"] = yaml.safe_load(open(root / args["right_robot_file"] / "config.yml", "r", encoding="utf-8"))
    return args


def build_task_env(
    task_name: str,
    seed: int,
    config_name: str = "demo_clean",
    root: Path | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Instantiate env and call setup_demo. Caller must close env when done."""
    root = root or robotwin_root()
    prev_cwd = os.getcwd()
    os.chdir(root)
    try:
        ensure_robotwin_on_path(root)
        args = build_args(task_name, config_name=config_name, root=root)
        module = importlib.import_module(f"envs.{task_name}")
        env_cls = getattr(module, task_name)
        env = env_cls()
        env.setup_demo(now_ep_num=0, seed=int(seed), is_test=True, **args)
        return env, args
    finally:
        os.chdir(prev_cwd)
