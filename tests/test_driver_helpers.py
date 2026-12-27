import pytest

from harness.robotwin_driver import _RTMotionHandle, brake_speed_profile, target_pose7
from harness.schemas import MoveToward, Pose3D, Translate


def test_target_pose7_carries_move_toward_orientation():
    base = [0.0, 0.0, 1.0, 0.7036, 0.0, 0.0, 0.7106]
    target = Pose3D.from_pose_list([0.3, -0.1, 0.9, 0.5, -0.5, 0.5, 0.5])
    out = target_pose7(base, (0.6, 0.8, 0.0), 0.25, MoveToward(target=target))
    assert out[:3] == pytest.approx([0.15, 0.2, 1.0])
    assert out[3:] == pytest.approx([0.5, -0.5, 0.5, 0.5])


def test_target_pose7_translate_keeps_current_orientation():
    base = [0.0, 0.0, 1.0, 0.7036, 0.0, 0.0, 0.7106]
    out = target_pose7(base, (0.0, 0.0, -1.0), 0.1, Translate(axis="down", max_dist=0.1))
    assert out[:3] == pytest.approx([0.0, 0.0, 0.9])
    assert out[3:] == pytest.approx(base[3:])


def test_brake_speed_profile_decelerates_linearly_and_matches_v2_over_2a():
    speeds = brake_speed_profile(0.2, 0.5, 0.02)
    assert len(speeds) == 19
    assert speeds[0] == pytest.approx(0.19)
    assert speeds[-1] == pytest.approx(0.01)
    assert speeds[0] - speeds[1] == pytest.approx(0.01)
    distance = sum(speeds) * 0.02
    assert distance == pytest.approx(0.2**2 / (2 * 0.5), abs=0.005)


def test_brake_speed_profile_zero_returns_empty():
    assert brake_speed_profile(0.0, 0.5, 0.02) == []
    assert brake_speed_profile(0.005, 0.5, 0.02) == []


def test_motion_handle_speed_profile_constant_and_fast_then_slow():
    h = _RTMotionHandle(
        arm="right", direction=(0.0, 0.0, -1.0), intended_dist=0.2, planned_dist=0.2, speed=0.2,
        profile="constant", slow_factor=0.25, nominal_speed=0.1,
    )
    assert h.v_cmd(0.05) == pytest.approx(0.2)
    assert h.v_cmd(0.19) == pytest.approx(0.2)
    h2 = _RTMotionHandle(
        arm="right", direction=(0.0, 0.0, -1.0), intended_dist=0.2, planned_dist=0.2, speed=0.2,
        profile="fast_then_slow", slow_factor=0.25, nominal_speed=0.1,
    )
    assert h2.v_cmd(0.14) == pytest.approx(0.2)
    assert h2.v_cmd(0.17) == pytest.approx(0.2 * (1.0 - 0.5 * 0.75))
    assert h2.v_cmd(0.20) == pytest.approx(0.05)
    assert h2.v_cmd(0.5) == pytest.approx(0.05)
