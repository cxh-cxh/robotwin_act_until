import re

import numpy as np
import pytest
from PIL import Image

from harness.agent_workspace import (
    API_MD,
    FEEDBACK_PROFILE_TEMPLATE,
    policy_skeleton,
    render_task_md,
    write_agent_workspace,
)
from harness.primitives import load_policy, validate_policy_source


def test_write_agent_workspace_files_and_initial_frame(tmp_path):
    frame = np.full((240, 320, 3), 128, dtype=np.uint8)
    info = write_agent_workspace(
        tmp_path / "ws",
        task_name="place_empty_cup",
        instruction="Pick up the cup and place it on the coaster.",
        success_description="The cup rests on the coaster and the gripper is open.",
        initial_frame=frame,
        seed=0,
    )
    out = tmp_path / "ws"
    assert info["files"] == ["API.md", "TASK.md", "feedback_profile.md", "initial_frame.png", "policy_v0.py"]
    img = Image.open(out / "initial_frame.png")
    assert img.size == (320, 240)
    task = (out / "TASK.md").read_text(encoding="utf-8")
    assert "Pick up the cup and place it on the coaster." in task
    assert "initial_frame.png" in task
    assert "320x240" in task
    fb = (out / "feedback_profile.md").read_text(encoding="utf-8")
    assert fb == FEEDBACK_PROFILE_TEMPLATE


def test_skeleton_is_blank_valid_policy_without_strategy(tmp_path):
    path = tmp_path / "policy_v0.py"
    path.write_text(policy_skeleton("place_empty_cup"), encoding="utf-8")
    validate_policy_source(str(path))
    module = load_policy(str(path))
    assert callable(module.run_policy)
    src = path.read_text(encoding="utf-8")
    assert "pass" in src
    assert "ctx.get_camera_frame(" in src and "ctx.select_arm(" in src
    # no empirical strategy/hint leakage in the skeleton
    for banned in ("0.0405", "0.2036", "fast_then_slow", "micro_lift", "fast_then", "retry", "locate("):
        assert banned not in src


def test_api_reference_is_generic_and_leaks_no_task_hints():
    lower = API_MD.lower()
    # required generic vision-only interface content
    for token in ("get_camera_frame(", "select_arm(", "get_arm(", "get_ee_pose(", "CameraFrame",
                  "depth_m", "world_points", "intrinsic", "extrinsic_cv", "move_to(", "move_relative(",
                  "set_gripper(", "act_until(", "check(", "require(", "nudge_until(", "run_policy",
                  "MonitorReading", "ActResult", "fast_then_slow", "task_info", "telemetry.json",
                  "video_hud.mp4"):
        assert token.lower() in lower, token
    # ground-truth simulator helpers must not be advertised to the coding agent
    for forbidden in ("locate(", "choose_grasp_pose", "get_functional_point", "env.cup", "env.coaster",
                      "actor pose", "object pose"):
        assert forbidden.lower() not in lower, forbidden
    # no task-specific objects, predicate vocabulary, geometry offsets or strategy advice
    for word in ("cup", "mug", "coaster", "plate", "skillet", "bread", "bottle", "dustbin", "straddle",
                 "seated", "resting", "tipped", "slipped", "object_offset", "object_grasp_offset",
                 "table_z", "micro_lift", "perturbation", "perturb", "oracle", "refactor", "overshoot formula"):
        assert not re.search(r"\b" + re.escape(word) + r"\b", lower), word
    # the only "overshoot" occurrence is the generic ActResult field name
    assert lower.count("overshoot") == lower.count("brake_overshoot_m")


def test_render_task_md_contains_no_geometry_or_offsets():
    md = render_task_md("place_empty_cup", "Pick up the cup and place it on the coaster.", "Success text.", 3, (320, 240))
    assert "Pick up the cup and place it on the coaster." in md
    assert "seed 3" in md and "320x240" in md
    assert "0.0405" not in md and "0.2036" not in md and "offset" not in md.lower()
