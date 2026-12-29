import json

import pytest

from harness.primitives import PolicyValidationError
from harness.runner import (
    aggregate_cell,
    format_matrix_table,
    parse_named_paths,
    run_cli,
    run_episode,
)


def test_parse_named_paths_accepts_name_equals_path():
    assert parse_named_paths(["fast=policies/a.py", "slow=C:/x/b.py"]) == {
        "fast": "policies/a.py",
        "slow": "C:/x/b.py",
    }


@pytest.mark.parametrize("bad", [["noequals"], ["=missing_name"], ["name="]])
def test_parse_named_paths_rejects_malformed(bad):
    with pytest.raises(ValueError):
        parse_named_paths(bad)


def test_aggregate_cell_counts_successes_and_errors():
    episodes = [
        {"seed": 0, "success": True, "error": None, "exp_id": "a__b__seed0", "out_dir": "runs/x/a"},
        {"seed": 1, "success": False, "error": "RuntimeError: boom", "exp_id": "a__b__seed1", "out_dir": "runs/x/b"},
        {"seed": 2, "success": False, "error": None, "exp_id": "a__b__seed2", "out_dir": "runs/x/c"},
    ]
    cell = aggregate_cell("fast", "dual", episodes)
    assert cell["policy"] == "fast" and cell["monitor"] == "dual"
    assert cell["n"] == 3
    assert cell["successes"] == 1
    assert cell["success_rate"] == pytest.approx(1 / 3)
    assert cell["policy_errors"] == 1
    assert cell["per_seed"] == {"0": True, "1": False, "2": False}


def test_format_matrix_table_renders_grid_and_rates():
    summary = {
        "policies": ["fast", "slow"],
        "monitors": ["dual", "head"],
        "cells": {
            "fast::dual": {"n": 2, "successes": 2, "success_rate": 1.0, "policy_errors": 0},
            "fast::head": {"n": 2, "successes": 1, "success_rate": 0.5, "policy_errors": 0},
            "slow::dual": {"n": 2, "successes": 1, "success_rate": 0.5, "policy_errors": 0},
            "slow::head": {"n": 2, "successes": 0, "success_rate": 0.0, "policy_errors": 0},
        },
    }
    table = format_matrix_table(summary)
    lines = table.strip().splitlines()
    assert "policy" in lines[0] and "dual" in lines[0] and "head" in lines[0]
    assert any("fast" in ln and "100%" in ln and "50%" in ln for ln in lines[1:])
    assert any("slow" in ln and "0%" in ln for ln in lines[1:])


def test_run_cli_validate_ok_and_invalid(tmp_path):
    good = tmp_path / "good.py"
    good.write_text(
        "from harness.primitives import PolicyContext\n\n"
        "def run_policy(ctx: PolicyContext, task_info: dict) -> None:\n"
        "    pass\n",
        encoding="utf-8",
    )
    bad = tmp_path / "bad.py"
    bad.write_text(
        "import torch\nfrom harness.primitives import PolicyContext\n\n"
        "def run_policy(ctx: PolicyContext, task_info: dict) -> None:\n"
        "    pass\n",
        encoding="utf-8",
    )
    assert run_cli(["validate", "--policy", str(good)]) == 0
    assert run_cli(["validate", "--policy", str(bad)]) == 1


def test_vision_runner_refuses_ground_truth_oracle_monitor(tmp_path):
    policy = tmp_path / "p.py"
    policy.write_text(
        "from harness.primitives import PolicyContext\n\n"
        "def run_policy(ctx: PolicyContext, task_info: dict) -> None:\n"
        "    pass\n",
        encoding="utf-8",
    )
    monitor = tmp_path / "m.yaml"
    monitor.write_text(
        "name: oracle\nlatency_ms: 30\nsample_interval_ms: 30\ncameras: [head_camera]\nbackend: vlm\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="vision-only runner"):
        run_episode(
            task="place_empty_cup",
            policy_path=str(policy),
            monitor_path=str(monitor),
            perceive_path=None,
            seed=0,
            exp_id="should_not_run",
            runs_root=str(tmp_path / "runs"),
            video=False,
            verbose=False,
        )


def _setup_fake_human_episode(tmp_path, monkeypatch, *, start_ok: bool):
    import numpy as np
    import harness.gui_monitor as gui_mod
    import harness.robotwin_driver as driver_mod
    import harness.robotwin_env as env_mod

    policy = tmp_path / "p.py"
    policy.write_text(
        "from harness.primitives import PolicyContext\n\n"
        "def run_policy(ctx: PolicyContext, task_info: dict) -> None:\n"
        "    pass\n",
        encoding="utf-8",
    )
    monitor = tmp_path / "m.yaml"
    monitor.write_text(
        "name: human_head\nlatency_ms: 200\nsample_interval_ms: 250\n"
        "cameras: [head_camera]\nbackend: human\n",
        encoding="utf-8",
    )

    class _FakeEnv:
        _camera_monitor = None
        _monitor_captured = False

    class _FakeDriver:
        def __init__(self, env, adapter, perceive_cfg=None, seed=0, vision_only=True):
            self.arm = None
            self.now = 0.0
            self.dt_sim = 0.01
            self.perturbation_log = []

        def capture_frame(self, camera="head_camera"):
            return None

        def render_frames(self):
            return {"head_camera": np.zeros((16, 16, 3), dtype=np.uint8)}

        def select_arm(self, arm):
            self.arm = arm

        def get_arm(self):
            return self.arm

        def get_ee_pose(self):
            return None

        def plan_motion(self, *a, **kw):
            return None

        def advance(self, *a, **kw):
            return None

        def brake(self, *a, **kw):
            return None

        def hold(self, *a, **kw):
            return None

        def set_gripper(self, *a, **kw):
            return None

        def get_task_info(self):
            return {"task": "place_empty_cup", "instruction": "pick", "target": "cup", "receptacle": "coaster"}

        def task_success(self):
            return False

        def close(self):
            pass

    class _FakeGui:
        def __init__(self, **kwargs):
            self.closed = False
            self.alive = True
            self._init_error = None

        def wait_for_start(self):
            return start_ok

        def wait_for_decision(self, *args, **kwargs):
            return None

        def clear_pending(self):
            pass

        def close(self):
            self.closed = True

    monkeypatch.setattr(env_mod, "build_task_env", lambda *a, **kw: (_FakeEnv(), None))
    monkeypatch.setattr(driver_mod, "RoboTwinDriver", _FakeDriver)
    monkeypatch.setattr(gui_mod, "HumanFeedbackWindow", _FakeGui)
    return policy, monitor


def test_run_episode_ready_gate_prints_marker_and_marks_ready_aborted(tmp_path, monkeypatch, capsys):
    policy, monitor = _setup_fake_human_episode(tmp_path, monkeypatch, start_ok=False)
    summary = run_episode(
        task="place_empty_cup",
        policy_path=str(policy),
        monitor_path=str(monitor),
        perceive_path=None,
        seed=1,
        exp_id="test_ready",
        runs_root=str(tmp_path / "runs"),
        video=False,
        verbose=False,
        human_ready_gate=True,
    )
    out = capsys.readouterr().out
    assert "[runner] READY exp_id=test_ready" in out
    meta = json.loads((tmp_path / "runs" / "place_empty_cup" / "test_ready" / "meta.json").read_text(encoding="utf-8"))
    assert meta["started"] is False
    assert meta["episode_status"] == "ready_aborted"
    assert meta["task_success"] is False
    assert meta["error"] is None
    assert summary["num_phases"] == 0


def test_run_episode_ready_gate_started_true_preserves_ok_status(tmp_path, monkeypatch, capsys):
    policy, monitor = _setup_fake_human_episode(tmp_path, monkeypatch, start_ok=True)
    run_episode(
        task="place_empty_cup",
        policy_path=str(policy),
        monitor_path=str(monitor),
        perceive_path=None,
        seed=1,
        exp_id="test_ok",
        runs_root=str(tmp_path / "runs"),
        video=False,
        verbose=False,
        human_ready_gate=True,
    )
    out = capsys.readouterr().out
    assert "[runner] READY exp_id=test_ok" in out
    meta = json.loads((tmp_path / "runs" / "place_empty_cup" / "test_ok" / "meta.json").read_text(encoding="utf-8"))
    assert meta["started"] is True
    assert meta["episode_status"] == "ok"


def test_run_episode_broken_gui_marks_infra_error_not_ready_aborted(tmp_path, monkeypatch, capsys):
    import harness.gui_monitor as gui_mod

    policy, monitor = _setup_fake_human_episode(tmp_path, monkeypatch, start_ok=False)

    class _DeadGui:
        def __init__(self, **kwargs):
            self.alive = False
            self._init_error = "TclError: no display name"

        def wait_for_start(self):
            raise AssertionError("wait_for_start must not be called when GUI is dead")

        def wait_for_decision(self, *args, **kwargs):
            return None

        def clear_pending(self):
            pass

        def close(self):
            pass

    monkeypatch.setattr(gui_mod, "HumanFeedbackWindow", _DeadGui)
    run_episode(
        task="place_empty_cup",
        policy_path=str(policy),
        monitor_path=str(monitor),
        perceive_path=None,
        seed=1,
        exp_id="test_dead_gui",
        runs_root=str(tmp_path / "runs"),
        video=False,
        verbose=False,
        human_ready_gate=True,
    )
    out = capsys.readouterr().out
    assert "[runner] READY" not in out
    meta = json.loads((tmp_path / "runs" / "place_empty_cup" / "test_dead_gui" / "meta.json").read_text(encoding="utf-8"))
    assert meta["started"] is False
    assert meta["episode_status"] == "infra_error"
    assert "no display" in str(meta["error"])
