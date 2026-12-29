import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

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
from harness.schemas import Pose3D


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
    assert "ctx.locate(" in src and "ctx.select_arm(" in src
    # no empirical strategy/hint leakage in the skeleton
    for banned in ("0.0405", "0.2036", "fast_then_slow", "micro_lift", "fast_then", "retry", "get_camera_frame("):
        assert banned not in src


def test_api_reference_is_generic_and_leaks_no_task_hints():
    lower = API_MD.lower()
    # required generic vision-only interface content
    for token in ("locate(", "locate_all(", "locate_objects(", "select_arm(", "get_arm(", "get_ee_pose(",
                  "CoarseAnchor", "valid_depth_ratio", "Pose3D.top_down", "move_to(", "move_relative(",
                  "set_gripper(", "act_until(", "check(", "require(", "run_policy",
                  "MonitorReading", "ActResult", "fast_then_slow", "task_info", "telemetry.json",
                  "video_hud.mp4"):
        assert token.lower() in lower, token
    # ground-truth simulator helpers must not be advertised to the coding agent
    for forbidden in ("get_camera_frame(", "CameraFrame", "nudge_until(", "choose_grasp_pose",
                      "get_functional_point", "env.cup", "env.coaster", "actor pose", "object pose"):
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


def test_v1_binds_semantic_slots_and_does_not_release_on_lowering_abort():
    root = Path(__file__).resolve().parent.parent
    source = root / "agent_workspace/place_empty_cup/policy_v1.py"
    snapshot = root / "iterations/place_empty_cup/round_01/policy_v1.py"
    assert source.read_bytes() == snapshot.read_bytes()
    policy = load_policy(str(source))
    ctx = Mock()
    ctx.locate.side_effect = [
        SimpleNamespace(center=(-0.1, 0.0, 0.80), top_z=0.82),
        SimpleNamespace(center=(0.1, 0.0, 0.74), top_z=0.74),
    ]
    ctx.get_ee_pose.return_value = Pose3D.top_down(0, 0, 1.0)
    ctx.act_until.side_effect = [SimpleNamespace(stopped_by="complete"), SimpleNamespace(stopped_by="abort")]
    policy.run_policy(ctx, {"target": "block", "receptacle": "tray"})
    assert [call.args for call in ctx.locate.call_args_list] == [("block",), ("tray",)]
    assert [call.args[0] for call in ctx.set_gripper.call_args_list] == [0.0]
    assert "block" in ctx.act_until.call_args_list[0].kwargs["until"]
    assert "tray" in ctx.act_until.call_args_list[1].kwargs["until"]
