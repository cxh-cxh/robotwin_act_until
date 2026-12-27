import pytest

from harness.robotwin_driver import _RTMotionHandle, brake_speed_profile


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
