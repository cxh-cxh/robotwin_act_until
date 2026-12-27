import math
from dataclasses import asdict

import pytest

from harness.schemas import (
    ActResult,
    Anchor3D,
    MonitorReading,
    MonitorStatus,
    MoveToward,
    Pose3D,
    Rotate,
    Translate,
    count_oscillations,
    resolve_motion,
)


def test_monitor_status_enum_values():
    assert MonitorStatus.CONTINUE.value == "continue"
    assert MonitorStatus.COMPLETE.value == "complete"
    assert MonitorStatus.ABORT.value == "abort"
    assert MonitorStatus.UNKNOWN.value == "unknown"


def test_monitor_reading_defaults_and_fields():
    r = MonitorReading(
        phase_id=2,
        condition="gripper straddles rim",
        sample_time_s=1.0,
        deliver_time_s=1.3,
        status=MonitorStatus.CONTINUE,
        prob=0.4,
    )
    assert r.abort_prob == 0.0
    assert r.raw_output == ""
    assert r.deliver_time_s - r.sample_time_s == pytest.approx(0.3)


def test_pose3d_identity_orientation_to_list():
    assert Pose3D(0.1, 0.2, 0.3).to_list() == pytest.approx([0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0])


def test_pose3d_yaw_quarter_turn_quaternion():
    q = Pose3D(0.0, 0.0, 0.0, yaw=math.pi / 2).to_list()
    assert q[3:] == pytest.approx([math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)], abs=1e-9)


def test_pose3d_roundtrip_from_pose_list():
    pose = Pose3D(0.1, -0.2, 0.3, roll=0.2, pitch=-0.1, yaw=0.7)
    again = Pose3D.from_pose_list(pose.to_list())
    assert [again.x, again.y, again.z] == pytest.approx([0.1, -0.2, 0.3])
    assert [again.roll, again.pitch, again.yaw] == pytest.approx([0.2, -0.1, 0.7], abs=1e-9)


def test_pose3d_from_pose_list_preserves_exact_quaternion_at_gimbal_lock():
    q = (0.5, -0.5, 0.5, 0.5)
    pose = Pose3D.from_pose_list([0.1, 0.2, 0.3, *q])
    assert pose.to_list()[3:] == pytest.approx(q, abs=1e-9)


def test_anchor3d_to_pose_carries_suggested_quaternion():
    a = Anchor3D(x=0.0, y=0.0, z=0.9, quat=(0.5, -0.5, 0.5, 0.5))
    p = a.to_pose(z_offset=0.1)
    assert p.to_list() == pytest.approx([0.0, 0.0, 1.0, 0.5, -0.5, 0.5, 0.5])


def test_anchor3d_to_pose_with_offsets():
    a = Anchor3D(x=0.1, y=0.2, z=0.025, label="cup", yaw=0.5)
    p = a.to_pose(z_offset=0.18)
    assert isinstance(p, Pose3D)
    assert p.to_list()[:3] == pytest.approx([0.1, 0.2, 0.205])
    assert p.yaw == pytest.approx(0.5)


@pytest.mark.parametrize(
    "axis,expected",
    [
        ("down", (0.0, 0.0, -1.0)),
        ("up", (0.0, 0.0, 1.0)),
        ("+x", (1.0, 0.0, 0.0)),
        ("-y", (0.0, -1.0, 0.0)),
        ("z", (0.0, 0.0, 1.0)),
    ],
)
def test_translate_axis_directions(axis, expected):
    direction, total = resolve_motion(Translate(axis=axis, max_dist=0.2), (0.0, 0.0, 0.3))
    assert direction == pytest.approx(expected)
    assert total == pytest.approx(0.2)


def test_translate_vec_is_normalized():
    direction, total = resolve_motion(Translate(vec=(3.0, 4.0, 0.0), max_dist=0.1), (0.0, 0.0, 0.0))
    assert direction == pytest.approx((0.6, 0.8, 0.0))
    assert total == pytest.approx(0.1)


def test_move_toward_direction_and_capped_distance():
    motion = MoveToward(target=Pose3D(0.3, 0.4, 0.2))
    direction, total = resolve_motion(motion, (0.0, 0.0, 0.2))
    assert direction == pytest.approx((0.6, 0.8, 0.0))
    assert total == pytest.approx(0.5)

    capped = MoveToward(target=Pose3D(0.3, 0.4, 0.2), max_dist=0.2)
    _, total_capped = resolve_motion(capped, (0.0, 0.0, 0.2))
    assert total_capped == pytest.approx(0.2)


def test_move_toward_accepts_anchor_target():
    anchor = Anchor3D(x=0.0, y=0.0, z=0.1)
    direction, total = resolve_motion(MoveToward(target=anchor), (0.0, 0.0, 0.3))
    assert direction == pytest.approx((0.0, 0.0, -1.0))
    assert total == pytest.approx(0.2)


def test_rotate_produces_no_translation():
    direction, total = resolve_motion(Rotate(axis="yaw", angle_rad=0.5), (0.1, 0.2, 0.3))
    assert direction == pytest.approx((0.0, 0.0, 0.0))
    assert total == pytest.approx(0.0)


def test_act_result_serialization_contains_plan_fields():
    result = ActResult(
        phase_id=3,
        phase_name="descend_to_grasp",
        stopped_by="complete",
        start_pose=[0, 0, 0.2, 1, 0, 0, 0],
        trigger_pose=[0, 0, 0.1, 1, 0, 0, 0],
        final_pose=[0, 0, 0.09, 1, 0, 0, 0],
        brake_overshoot_m=0.01,
        elapsed_s=1.5,
        num_checks=5,
        min_prob=0.2,
        oscillation_count=2,
    )
    payload = asdict(result)
    assert payload["stopped_by"] == "complete"
    assert payload["brake_overshoot_m"] == pytest.approx(0.01)
    assert set(payload) >= {
        "phase_id",
        "phase_name",
        "stopped_by",
        "start_pose",
        "trigger_pose",
        "final_pose",
        "brake_overshoot_m",
        "elapsed_s",
        "num_checks",
        "min_prob",
        "oscillation_count",
    }


def test_count_oscillations_counts_direction_reversals():
    assert count_oscillations([]) == 0
    assert count_oscillations([0.4, 0.5, 0.6]) == 0
    assert count_oscillations([0.4, 0.6, 0.4, 0.6]) == 2
    assert count_oscillations([0.4, 0.41, 0.6, 0.59, 0.3]) == 1
