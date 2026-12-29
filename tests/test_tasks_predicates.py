from types import SimpleNamespace

import numpy as np
import pytest

from harness.schemas import Anchor3D
from harness.tasks import PlaceEmptyCupAdapter


class FakeActor:
    def __init__(self, p, fp=None):
        self.p = np.asarray(p, dtype=float)
        self.fp = np.asarray(fp if fp is not None else p, dtype=float)

    def get_pose(self):
        return SimpleNamespace(p=self.p)

    def get_functional_point(self, idx, ret="pose"):
        return SimpleNamespace(p=self.fp)


class FakeRobot:
    def __init__(self, ee, gval):
        self.ee = np.asarray(ee, dtype=float)
        self.gval = float(gval)

    def _pose(self):
        return list(self.ee) + [0.5, -0.5, 0.5, 0.5]

    def get_right_ee_pose(self):
        return self._pose()

    def get_left_ee_pose(self):
        return self._pose()

    def get_right_gripper_val(self):
        return self.gval

    def get_left_gripper_val(self):
        return self.gval


def _xyz(p):
    return [p.x, p.y, p.z] if isinstance(p, Anchor3D) else p


class FakeEnv:
    def __init__(self, cup_p, coaster_p, ee, gval=1.0, success=False):
        self.cup = FakeActor(_xyz(cup_p))
        self.coaster = FakeActor(_xyz(coaster_p))
        self.robot = FakeRobot(ee, gval)
        self._success = success

    def check_success(self):
        return self._success


INIT = np.array([0.2891, -0.1752, 0.74])
GRASP = Anchor3D(x=0.3296, y=-0.1752, z=0.9436)
ZONE = Anchor3D(x=0.0608, y=-0.1912, z=0.74)


def make_adapter_and_state(cup_p=INIT, zone=ZONE, was_lifted=False):
    adapter = PlaceEmptyCupAdapter()
    state = {
        "object_initial_pos": INIT.copy(),
        "grasp_anchor": GRASP,
        "zone_anchor": zone,
        "was_lifted": was_lifted,
    }
    return adapter, state


def test_task_info_is_sanitized_to_task_requirement_and_semantic_slots():
    adapter, state = make_adapter_and_state()
    info = adapter.task_info(None, "right", state)
    assert set(info) == {"task", "instruction", "target", "receptacle"}
    assert info["task"] == "place_empty_cup"
    assert info["instruction"] == "Pick up the cup and place it on the coaster."
    assert info["target"] == "cup" and info["receptacle"] == "coaster"
    for leaked in ("arm", "table_z", "object_grasp_offset_z", "object_offset_xy", "target_object", "target_zone"):
        assert leaked not in info


def test_generic_natural_language_condition_synonyms_match():
    adapter, state = make_adapter_and_state()
    env = FakeEnv(INIT, ZONE, ee=[GRASP.x, GRASP.y, GRASP.z], gval=1.0)
    assert adapter.evaluate(env, "right", "the gripper is positioned around the cup rim", state)[0] is True
    env = FakeEnv(INIT, ZONE, ee=[GRASP.x, GRASP.y, GRASP.z + 0.05], gval=1.0)
    assert adapter.evaluate(env, "right", "gripper is centered over the cup", state)[0] is True
    env = FakeEnv([0.2886, -0.1732, 0.80], ZONE, ee=[0.2886, -0.1732, 1.0], gval=0.0)
    assert adapter.evaluate(env, "right", "the cup is lifted off the table", state)[0] is True
    env = FakeEnv([ZONE.x, ZONE.y, 0.748], ZONE, ee=[ZONE.x + 0.04, ZONE.y, ZONE.z + 0.2036], gval=1.0)
    assert adapter.evaluate(env, "right", "cup sitting on the coaster", state)[0] is True
    env = FakeEnv([ZONE.x, ZONE.y, 0.81], ZONE, ee=[ZONE.x + 0.04, ZONE.y, ZONE.z + 0.30], gval=0.0)
    assert adapter.evaluate(env, "right", "cup is directly above the coaster", state)[0] is True
    assert adapter.evaluate(env, "right", "the robot is dancing", state) == (None, 0.0)


def test_straddle_and_centered_predicates():
    adapter, state = make_adapter_and_state()
    env = FakeEnv(INIT, ZONE, ee=[GRASP.x, GRASP.y, GRASP.z], gval=1.0)
    truth, score = adapter.evaluate(env, "right", "gripper fingers straddle mug rim", state)
    assert truth is True and score > 0.5
    env.robot.ee = np.array([GRASP.x + 0.03, GRASP.y, GRASP.z])
    truth, score = adapter.evaluate(env, "right", "gripper fingers straddle mug rim", state)
    assert truth is False and score < 0
    env.robot.ee = np.array([GRASP.x, GRASP.y, GRASP.z + 0.05])
    truth, score = adapter.evaluate(env, "right", "gripper centered directly above mug rim", state)
    assert truth is True and score > 0
    env.robot.ee = np.array([GRASP.x + 0.02, GRASP.y, GRASP.z + 0.05])
    truth, _ = adapter.evaluate(env, "right", "gripper centered directly above mug rim", state)
    assert truth is False


def test_lifted_and_slipped_predicates_with_state():
    adapter, state = make_adapter_and_state()
    ee_lifted = [0.2886, -0.1732, 1.03]
    env = FakeEnv([0.2886, -0.1732, 0.8174], ZONE, ee=ee_lifted, gval=0.0)
    truth, score = adapter.evaluate(env, "right", "cup is lifted clear of the table", state)
    assert truth is True and state["was_lifted"] is True
    # still held while lowering onto coaster (gripper closed, cup near table but tracked by EE)
    env = FakeEnv([ZONE.x, ZONE.y, 0.748], ZONE, ee=[ZONE.x + 0.04, ZONE.y, 0.952], gval=0.0)
    truth_hold, _ = adapter.evaluate(env, "right", "cup is lifted clear of the table", state)
    assert truth_hold is False
    truth_slip, _ = adapter.evaluate(env, "right", "cup slipped out of gripper", state)
    assert truth_slip is False
    # after opening the gripper the cup stays on the table, far below the raised EE -> slipped
    env = FakeEnv([ZONE.x, ZONE.y, 0.748], ZONE, ee=[ZONE.x + 0.04, ZONE.y, 1.03], gval=1.0)
    truth_slip, score = adapter.evaluate(env, "right", "cup slipped out of gripper", state)
    assert truth_slip is True and score > 0
    # a tipped cup that slid away from the gripper must NOT count as held, even though its z rose
    env = FakeEnv([0.3591, -0.2275, 0.7726], ZONE, ee=[0.309, -0.1736, 0.9154], gval=0.0)
    truth_lifted, _ = adapter.evaluate(env, "right", "cup is lifted clear of the table", state)
    assert truth_lifted is False


def test_seated_and_resting_predicates():
    adapter, state = make_adapter_and_state(was_lifted=True)
    ee_above = [ZONE.x + 0.0405, ZONE.y, ZONE.z + 0.2036]
    # held just above the coaster seat height -> seated
    env = FakeEnv([ZONE.x, ZONE.y, 0.756], ZONE, ee=ee_above, gval=0.0)
    truth, score = adapter.evaluate(env, "right", "cup seated on target coaster", state)
    assert truth is True and score > 0
    truth_rest, _ = adapter.evaluate(env, "right", "cup resting on target coaster", state)
    assert truth_rest is False  # gripper is still closed, not released
    # released on the coaster
    env = FakeEnv([ZONE.x, ZONE.y, 0.748], ZONE, ee=ee_above, gval=1.0)
    truth_rest, score = adapter.evaluate(env, "right", "cup resting on target coaster", state)
    assert truth_rest is True and score > 0
    # off-center cup -> both false
    env = FakeEnv([ZONE.x + 0.06, ZONE.y, 0.748], ZONE, ee=ee_above, gval=1.0)
    truth_rest, _ = adapter.evaluate(env, "right", "cup resting on target coaster", state)
    assert truth_rest is False


def test_abort_phrasings_with_over_and_been_are_not_misread_as_centered():
    # regression: 'been' contains 'ee' and 'tipped over' contains 'over'; an abort_if phrased this way
    # must evaluate as NOT tipped while the cup is still seated at its initial pose.
    adapter, state = make_adapter_and_state()
    ee_above = [GRASP.x, GRASP.y, GRASP.z + 0.10]
    env = FakeEnv(INIT, ZONE, ee=ee_above, gval=1.0)
    truth, score = adapter.evaluate(env, "right", "the cup has been tipped over or pushed away", state)
    assert truth is False and score < 0
    # and a centered condition still works with the word 'ee'
    env = FakeEnv(INIT, ZONE, ee=[GRASP.x, GRASP.y, GRASP.z + 0.05], gval=1.0)
    truth, score = adapter.evaluate(env, "right", "the ee is centered above the cup", state)
    assert truth is True and score > 0


def test_above_tipped_success_and_unknown_conditions():
    adapter, state = make_adapter_and_state()
    ee_above = [ZONE.x + 0.0405, ZONE.y, ZONE.z + 0.2036 + 0.1]
    env = FakeEnv([ZONE.x, ZONE.y, 0.81], ZONE, ee=ee_above, gval=0.0)
    truth, score = adapter.evaluate(env, "right", "cup directly above target coaster", state)
    assert truth is True and score > 0
    env = FakeEnv([INIT[0] + 0.08, INIT[1], 0.74], ZONE, ee=ee_above, gval=0.0)
    truth, score = adapter.evaluate(env, "right", "mug tipped over or pushed away", state)
    assert truth is True and score > 0
    env = FakeEnv(INIT, ZONE, ee=ee_above, gval=1.0, success=True)
    assert adapter.evaluate(env, "right", "task success", state)[0] is True
    env._success = False
    assert adapter.evaluate(env, "right", "task success", state)[0] is False
    assert adapter.evaluate(env, "right", "the robot looks happy", state) == (None, 0.0)


def test_visibility_heuristic_prefers_wrist_when_head_occluded():
    adapter, state = make_adapter_and_state()
    pre = [GRASP.x, GRASP.y, GRASP.z + 0.10]
    env = FakeEnv(INIT, ZONE, ee=pre, gval=1.0)
    head = adapter.visibility(env, "right", ["head_camera"], "gripper fingers straddle mug rim", state)
    wrist = adapter.visibility(env, "right", ["wrist"], "gripper fingers straddle mug rim", state)
    assert head < 0.35
    assert wrist > 0.8
    assert adapter.visibility(env, "right", ["head_camera", "wrist"], "x", state) > 0.8
    # lateral offset: head view no longer occluded
    env.robot.ee = np.array([GRASP.x + 0.10, GRASP.y, GRASP.z + 0.10])
    assert adapter.visibility(env, "right", ["head_camera"], "x", state) > 0.8
