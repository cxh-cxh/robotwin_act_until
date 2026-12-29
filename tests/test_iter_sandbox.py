import json
from pathlib import Path

from harness.iter_sandbox import (
    SandboxBundle,
    build_repair_prompt,
    cleanup_sandbox,
    prepare_round_sandbox,
)


def _make_fake_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "legacy_gt").mkdir(parents=True)
    (repo / "legacy_gt" / "secret.py").write_text("# secret gt\n", encoding="utf-8")
    (repo / "harness").mkdir(parents=True)
    (repo / "harness" / "secret.py").write_text("# secret harness\n", encoding="utf-8")
    ws = repo / "agent_workspace" / "demo_task"
    ws.mkdir(parents=True)
    (ws / "TASK.md").write_text("# Task: demo_task\n", encoding="utf-8")
    (ws / "API.md").write_text("# Policy API\n", encoding="utf-8")
    (ws / "feedback_profile.md").write_text("# Feedback profile\n", encoding="utf-8")
    (ws / "initial_frame.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (ws / "policy_v0.py").write_text("def run_policy(ctx, task_info):\n    pass\n", encoding="utf-8")
    return repo


def _minimal_telemetry(task: str, seed: int, exp_id: str) -> dict:
    return {
        "schema_version": 1,
        "task": task,
        "seed": seed,
        "exp_id": exp_id,
        "policy": f"agent_workspace/{task}/policy_v1.py",
        "monitor": {"name": "monitor_human_head_only", "backend": "human"},
        "success": False,
        "probe_history": [],
        "perception": [],
        "phases": [
            {
                "phase_id": 1,
                "phase_name": "approach",
                "kind": "move",
                "until": None,
                "abort_if": None,
                "start_time_s": 0.0,
                "events": [],
                "trajectory": [{"t": 0.0, "ee": [0.1, 0.2, 0.9], "speed": 0.05}],
                "samples": [],
                "summary": {"stopped_by": "complete", "elapsed_s": 0.5, "brake_overshoot_m": 0.0},
                "keyframe_events": {"phase_start_time_s": 0.0},
                "keyframes": "keyframes/phase_01_approach.png",
            }
        ],
    }


def test_prepare_round_sandbox_initial_round_isolates_and_excludes_leaks(tmp_path):
    repo = _make_fake_repo(tmp_path)
    ext = tmp_path / "ext"
    ext.mkdir()
    bundle = prepare_round_sandbox(repo, "demo_task", base_dir=ext)
    try:
        assert isinstance(bundle, SandboxBundle)
        assert not bundle.root.is_relative_to(repo)
        assert bundle.out_dir == bundle.root / "out"
        assert bundle.out_dir.is_dir()
        for rel in ("TASK.md", "API.md", "feedback_profile.md", "initial_frame.png", "history/policy_v0.py"):
            assert (bundle.root / rel).exists()
        assert not (bundle.root / "legacy_gt").exists()
        assert not (bundle.root / "harness").exists()
        assert not (bundle.root / ".git").exists()
        assert list(bundle.root.rglob("telemetry.json")) == []
        assert bundle.next_round == 1
        assert bundle.needs_observations_for_round is None
        assert bundle.history_rounds == []
    finally:
        cleanup_sandbox(bundle)


def test_prepare_round_sandbox_includes_all_history_without_monolithic_telemetry(tmp_path):
    repo = _make_fake_repo(tmp_path)
    r1 = repo / "iterations" / "demo_task" / "round_01"
    (r1 / "keyframes").mkdir(parents=True)
    (r1 / "perception").mkdir(parents=True)
    (r1 / "policy_v1.py").write_text("# v1\n", encoding="utf-8")
    (r1 / "round.json").write_text(json.dumps({"round": 1, "program": "policy_v1.py", "status": "completed", "success": False}), encoding="utf-8")
    (r1 / "telemetry.json").write_text(json.dumps(_minimal_telemetry("demo_task", 1, "e1")), encoding="utf-8")
    (r1 / "observations.md").write_text("# Round 1 obs\n", encoding="utf-8")
    (r1 / "keyframes" / "phase_01_approach.png").write_bytes(b"png1")
    (r1 / "perception" / "001_head.png").write_bytes(b"pngp1")

    r2 = repo / "iterations" / "demo_task" / "round_02"
    (r2 / "keyframes").mkdir(parents=True)
    (r2 / "policy_v2.py").write_text("# v2\n", encoding="utf-8")
    (r2 / "round.json").write_text(json.dumps({"round": 2, "program": "policy_v2.py", "status": "completed", "success": False}), encoding="utf-8")
    (r2 / "telemetry.json").write_text(json.dumps(_minimal_telemetry("demo_task", 2, "e2")), encoding="utf-8")
    (r2 / "keyframes" / "phase_01_approach.png").write_bytes(b"png2")

    ext = tmp_path / "ext"
    ext.mkdir()
    bundle = prepare_round_sandbox(repo, "demo_task", base_dir=ext)
    try:
        assert bundle.next_round == 3
        assert bundle.needs_observations_for_round == 2
        assert bundle.history_rounds == [1, 2]
        assert (bundle.root / "history" / "round_01" / "policy_v1.py").exists()
        assert (bundle.root / "history" / "round_02" / "policy_v2.py").exists()
        assert (bundle.root / "history" / "round_01" / "telemetry_digest.json").exists()
        assert (bundle.root / "history" / "round_02" / "telemetry_digest.json").exists()
        assert (bundle.root / "history" / "round_01" / "raw" / "phase_01_trajectory.csv").exists()
        assert (bundle.root / "history" / "round_02" / "raw" / "phase_01_trajectory.csv").exists()
        assert list(bundle.root.rglob("telemetry.json")) == []
        assert (bundle.root / "history" / "round_01" / "keyframes" / "phase_01_approach.png").exists()
        assert (bundle.root / "history" / "round_02" / "keyframes" / "phase_01_approach.png").exists()
        assert "out/observations.md" in bundle.user_prompt
        assert "out/policy_next.py" in bundle.user_prompt
        assert "out/proposal.json" in bundle.user_prompt
        # Repo itself was not mutated by prepare_round_sandbox
        assert not (r2 / "telemetry_digest.json").exists()
    finally:
        cleanup_sandbox(bundle)


def test_prepare_round_sandbox_ignores_non_completed_rounds_for_observations(tmp_path):
    repo = _make_fake_repo(tmp_path)
    r1 = repo / "iterations" / "demo_task" / "round_01"
    r1.mkdir(parents=True)
    (r1 / "policy_v1.py").write_text("# v1\n", encoding="utf-8")
    (r1 / "round.json").write_text(json.dumps({"round": 1, "program": "policy_v1.py", "status": "completed", "success": False}), encoding="utf-8")
    (r1 / "observations.md").write_text("# obs1\n", encoding="utf-8")

    r2 = repo / "iterations" / "demo_task" / "round_02"
    r2.mkdir(parents=True)
    (r2 / "policy_v2.py").write_text("# v2\n", encoding="utf-8")
    (r2 / "round.json").write_text(json.dumps({"round": 2, "program": "policy_v2.py", "status": "ready_aborted"}), encoding="utf-8")

    ext = tmp_path / "ext"
    ext.mkdir()
    bundle = prepare_round_sandbox(repo, "demo_task", base_dir=ext)
    try:
        assert bundle.needs_observations_for_round is None
        prompt = build_repair_prompt(["Forbidden import: torch"], needs_observations=False, require_policy=True)
        assert "Forbidden import: torch" in prompt
        assert "out/policy_next.py" in prompt
    finally:
        cleanup_sandbox(bundle)


def test_cleanup_sandbox_removes_directory(tmp_path):
    repo = _make_fake_repo(tmp_path)
    ext = tmp_path / "ext"
    ext.mkdir()
    bundle = prepare_round_sandbox(repo, "demo_task", base_dir=ext)
    assert bundle.root.exists()
    cleanup_sandbox(bundle)
    assert not bundle.root.exists()
