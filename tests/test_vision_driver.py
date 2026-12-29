"""Vision-only driver path: camera capture + lazy arm selection without any simulator object GT access."""
from types import SimpleNamespace

import numpy as np
import pytest

from harness.robotwin_driver import RoboTwinDriver
from harness.schemas import CameraFrame
from harness.tasks import get_adapter


class FakeCameraEntity:
    def __init__(self, pos_gl):
        self.pos_gl = pos_gl

    def get_picture(self, kind):
        assert kind == "Position"
        return self.pos_gl


class FakeCameras:
    def __init__(self, pos_gl, depth_mm):
        self.left_camera = FakeCameraEntity(pos_gl)
        self.right_camera = FakeCameraEntity(pos_gl)
        self._head = FakeCameraEntity(pos_gl)
        self.static_camera_list = [self._head]
        self.static_camera_name = ["head_camera"]
        self._depth_mm = depth_mm

    def get_depth(self):
        return {
            "head_camera": {"depth": self._depth_mm},
            "left_camera": {"depth": self._depth_mm},
            "right_camera": {"depth": self._depth_mm},
        }


class FakeRobot:
    def get_right_ee_pose(self):
        return [0.3, -0.3, 0.94, 1.0, 0.0, 0.0, 0.0]

    def get_left_ee_pose(self):
        return [-0.3, -0.3, 0.94, 1.0, 0.0, 0.0, 0.0]

    def get_right_gripper_val(self):
        return 1.0

    def get_left_gripper_val(self):
        return 1.0


class FakeEnvWithoutObjectGT:
    """Deliberately has NO .cup/.coaster attributes: vision-only driver init/capture must not need them."""

    def __init__(self):
        h, w = 4, 5
        self.scene = SimpleNamespace(get_timestep=lambda: 0.004)
        self.robot = FakeRobot()
        pos_gl = np.zeros((h, w, 4), dtype=np.float64)
        pos_gl[..., 0] = 0.1
        pos_gl[..., 1] = -0.2
        pos_gl[..., 2] = -1.5  # 1.5 m in front of camera in GL camera space
        depth_mm = np.full((h, w), 1500.0, dtype=np.float64)
        depth_mm[0, 0] = 0.0  # invalid pixel
        self.cameras = FakeCameras(pos_gl, depth_mm)
        self._obs = {
            "observation": {
                "head_camera": {
                    "rgb": np.full((h, w, 3), 128, dtype=np.uint8),
                    "intrinsic_cv": np.array([[100.0, 0.0, 2.0], [0.0, 100.0, 2.0], [0.0, 0.0, 1.0]]),
                    "extrinsic_cv": np.eye(4),
                    "cam2world_gl": np.eye(4),
                }
            }
        }

    def get_obs(self):
        return self._obs

    def check_success(self):
        return False


class ForbiddenGTAdapter:
    target_object = "cup"
    target_zone = "coaster"

    def select_arm(self, env):
        raise AssertionError("GT select_arm must not be called in vision-only mode")

    def anchor(self, env, name, arm):
        raise AssertionError("GT anchor must not be called in vision-only mode")

    def get_actor(self, env, name):
        raise AssertionError("GT get_actor must not be called in vision-only mode")


def test_vision_driver_init_does_not_read_object_ground_truth():
    env = FakeEnvWithoutObjectGT()
    driver = RoboTwinDriver(env, ForbiddenGTAdapter(), vision_only=True, seed=0)
    assert driver.arm is None
    assert driver._gt_state is None
    with pytest.raises(RuntimeError):
        driver.get_ee_pose()
    driver.select_arm("left")
    assert driver.get_arm() == "left"
    assert driver.get_ee_pose().x == pytest.approx(-0.3)
    with pytest.raises(RuntimeError):
        driver.select_arm("right")


def test_vision_driver_capture_frame_uses_only_camera_data():
    env = FakeEnvWithoutObjectGT()
    driver = RoboTwinDriver(env, ForbiddenGTAdapter(), vision_only=True, seed=0)
    driver.select_arm("right")
    frame = driver.capture_frame("head_camera")
    assert isinstance(frame, CameraFrame)
    assert frame.camera == "head_camera"
    assert frame.rgb.shape == (4, 5, 3)
    assert frame.depth_m.shape == (4, 5)
    assert frame.depth_m[0, 0] == 0.0 and frame.depth_m[1, 1] == pytest.approx(1.5)
    assert frame.fx == 100.0 and frame.cx == 2.0
    # world_points = pos_gl @ R_gl.T + t_gl; identity model matrix -> pos_gl xyz where depth valid
    assert frame.world_points[1, 1] == pytest.approx([0.1, -0.2, -1.5], abs=1e-6)
    assert frame.world_points[0, 0] == pytest.approx([0.0, 0.0, 0.0])
    # alias 'wrist' resolves to the selected arm's wrist camera
    assert driver._resolve_camera_name("wrist") == "right_camera"
    # GT hooks are disabled in vision-only mode
    with pytest.raises(RuntimeError):
        driver.locate("cup")
    with pytest.raises(RuntimeError):
        driver.evaluate_condition("the cup is lifted off the table")


def test_vision_driver_exposes_semantic_task_slots_without_object_actors():
    driver = RoboTwinDriver(FakeEnvWithoutObjectGT(), get_adapter("place_empty_cup"), vision_only=True)
    assert driver.get_task_info() == {
        "task": "place_empty_cup",
        "instruction": "Pick up the cup and place it on the coaster.",
        "target": "cup",
        "receptacle": "coaster",
    }
