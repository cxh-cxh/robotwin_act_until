import io
import json
import subprocess
import tarfile
from pathlib import Path

import pytest

from harness.iter_transport import (
    LocalTransport,
    RemoteHostConfig,
    SSHTransport,
    sha256_file,
    sync_project,
    verify_archive_meta,
)


def _sample_meta(task="place_empty_cup", seed=1, exp_id="exp1", policy="agent_workspace/place_empty_cup/policy_v1.py", monitor="configs/monitor_human_head_only.yaml"):
    return {
        "task": task,
        "seed": seed,
        "exp_id": exp_id,
        "policy": policy,
        "monitor_config_path": monitor,
        "monitor": {"name": Path(monitor).stem},
        "success": False,
        "task_success": False,
        "episode_status": "ok",
        "error": None,
        "arm": "right",
        "episode_time_s": 5.2,
        "num_phases": 1,
    }


def _sample_telemetry(task="place_empty_cup", seed=1, exp_id="exp1"):
    return {
        "schema_version": 1,
        "task": task,
        "seed": seed,
        "exp_id": exp_id,
        "policy": f"agent_workspace/{task}/policy_v1.py",
        "monitor": {"name": "monitor_human_head_only"},
        "success": False,
        "probe_history": [],
        "perception": [],
        "phases": [
            {
                "phase_id": 1,
                "phase_name": "approach",
                "kind": "move",
                "start_time_s": 0.0,
                "events": [],
                "trajectory": [{"t": 0.0, "ee": [0.1, 0.2, 0.9], "speed": 0.0}],
                "samples": [],
                "summary": {"stopped_by": "complete", "elapsed_s": 0.4, "brake_overshoot_m": 0.0},
                "keyframe_events": {"phase_start_time_s": 0.0},
                "keyframes": "keyframes/phase_01_approach.png",
            }
        ],
    }


def test_verify_archive_meta_accepts_matching_and_rejects_mismatches():
    round_meta = {
        "task": "place_empty_cup",
        "seed": 1,
        "exp_id": "exp1",
        "program": "policy_v1.py",
        "monitor": "configs/monitor_human_head_only.yaml",
    }
    run_meta = _sample_meta()
    verify_archive_meta(round_meta, run_meta)

    for bad_key, bad_val in (
        ("task", "other_task"),
        ("seed", 99),
        ("exp_id", "wrong_exp"),
        ("policy", "agent_workspace/place_empty_cup/policy_v2.py"),
        ("monitor_config_path", "configs/monitor_human_iter.yaml"),
    ):
        bad = dict(run_meta)
        bad[bad_key] = bad_val
        if bad_key == "monitor_config_path":
            bad["monitor"] = {"name": "monitor_human_iter"}
        with pytest.raises(ValueError):
            verify_archive_meta(round_meta, bad)


def test_local_transport_collect_archives_bundle_excluding_video_and_builds_digest(tmp_path):
    repo = tmp_path / "repo"
    run_dir = repo / "runs" / "place_empty_cup" / "exp1"
    (run_dir / "keyframes").mkdir(parents=True)
    (run_dir / "perception").mkdir(parents=True)
    (run_dir / "meta.json").write_text(json.dumps(_sample_meta()), encoding="utf-8")
    (run_dir / "telemetry.json").write_text(json.dumps(_sample_telemetry()), encoding="utf-8")
    (run_dir / "human_feedback.md").write_text("# Human feedback\n", encoding="utf-8")
    (run_dir / "initial_frame.png").write_bytes(b"png")
    (run_dir / "keyframes" / "phase_01_approach.png").write_bytes(b"kf")
    (run_dir / "perception" / "001_head.png").write_bytes(b"perc")
    (run_dir / "video_hud.mp4").write_bytes(b"BIGVIDEO")

    round_dir = repo / "iterations" / "place_empty_cup" / "round_01"
    round_dir.mkdir(parents=True)
    round_meta = {
        "task": "place_empty_cup",
        "seed": 1,
        "exp_id": "exp1",
        "program": "policy_v1.py",
        "monitor": "configs/monitor_human_head_only.yaml",
    }

    transport = LocalTransport(repo)
    result = transport.collect_round(round_meta, round_dir)
    assert (round_dir / "meta.json").exists()
    assert (round_dir / "telemetry.json").exists()
    assert (round_dir / "telemetry_digest.json").exists()
    assert (round_dir / "raw" / "phase_01_trajectory.csv").exists()
    assert (round_dir / "keyframes" / "phase_01_approach.png").exists()
    assert (round_dir / "perception" / "001_head.png").exists()
    assert not (round_dir / "video_hud.mp4").exists()
    assert result["video_path"].endswith("video_hud.mp4")


def test_ssh_transport_launch_blocks_on_existing_tmux_or_active_runner(tmp_path):
    repo = tmp_path / "repo"
    policy = repo / "agent_workspace" / "place_empty_cup" / "policy_v1.py"
    policy.parent.mkdir(parents=True)
    policy.write_text("# p1\n", encoding="utf-8")

    def _fake_run(argv, **kwargs):
        cmd = argv[-1]
        if "8765" in cmd:
            return subprocess.CompletedProcess(argv, 0, stdout="OK", stderr="")
        if "tmux has-session" in cmd or "pgrep" in cmd:
            return subprocess.CompletedProcess(argv, 0, stdout="BUSY", stderr="")
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    transport = SSHTransport(repo, RemoteHostConfig(), runner=_fake_run)
    with pytest.raises(RuntimeError, match="busy|active|tmux"):
        transport.launch_round(
            task="place_empty_cup",
            policy_rel="agent_workspace/place_empty_cup/policy_v1.py",
            monitor="configs/monitor_human_head_only.yaml",
            perceive="configs/perceive_vision.yaml",
            seed=1,
            exp_id="exp1",
            tmux_name="rt_exp1",
        )


def test_ssh_transport_launch_uploads_only_policy_verifies_sha256_and_polls_ready(tmp_path):
    repo = tmp_path / "repo"
    policy = repo / "agent_workspace" / "place_empty_cup" / "policy_v1.py"
    policy.parent.mkdir(parents=True)
    policy.write_text("# p1\n", encoding="utf-8")
    expected_sha = sha256_file(policy)
    calls: list[list[str]] = []

    def _fake_run(argv, **kwargs):
        calls.append(list(argv))
        cmd = argv[-1]
        if argv[0] == "scp":
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
        if "8765" in cmd:
            return subprocess.CompletedProcess(argv, 0, stdout="OK", stderr="")
        if "tmux has-session" in cmd:
            return subprocess.CompletedProcess(argv, 0, stdout="FREE", stderr="")
        if "sha256sum" in cmd:
            return subprocess.CompletedProcess(argv, 0, stdout=f"{expected_sha}  policy_v1.py\n", stderr="")
        if "tmux new-session" in cmd:
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
        if "pilot_logs" in cmd:
            return subprocess.CompletedProcess(argv, 0, stdout="[runner] READY exp_id=exp1\n", stderr="")
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    transport = SSHTransport(repo, RemoteHostConfig(), runner=_fake_run, ready_poll_timeout_s=1.0, ready_poll_interval_s=0.01)
    info = transport.launch_round(
        task="place_empty_cup",
        policy_rel="agent_workspace/place_empty_cup/policy_v1.py",
        monitor="configs/monitor_human_head_only.yaml",
        perceive="configs/perceive_vision.yaml",
        seed=1,
        exp_id="exp1",
        tmux_name="rt_exp1",
    )
    assert info["status"] == "awaiting_human_start"
    assert info["tmux"] == "rt_exp1"
    assert any(c[0] == "scp" and str(policy) in c for c in calls)


def test_ssh_transport_legacy_round02_ready_fallback_and_active_collect_refusal(tmp_path):
    repo = tmp_path / "repo"
    round_dir = repo / "iterations" / "place_empty_cup" / "round_02"
    round_dir.mkdir(parents=True)
    round_meta = {
        "task": "place_empty_cup",
        "seed": 1,
        "exp_id": "iter02_coarse_head_seed1",
        "program": "policy_v2.py",
        "monitor": "configs/monitor_human_head_only.yaml",
        "tmux": "robotwin_iter02_coarse_head",
    }

    def _fake_run(argv, **kwargs):
        cmd = argv[-1]
        if "meta.json" in cmd and "test -f" in cmd:
            # Legacy round_02: no meta.json yet, tmux alive, initial_frame.png present
            return subprocess.CompletedProcess(argv, 0, stdout="META=0\nTMUX=1\nINIT=1\n", stderr="")
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    transport = SSHTransport(repo, RemoteHostConfig(), runner=_fake_run)
    assert transport.check_round_status(round_meta) == "awaiting_human_start"
    with pytest.raises(RuntimeError, match="still running|awaiting"):
        transport.collect_round(round_meta, round_dir)
    assert not (round_dir / "meta.json").exists()


def test_sync_project_allowlist_excludes_and_frozen_policy_sha_conflict(tmp_path):
    repo = tmp_path / "repo"
    (repo / "harness").mkdir(parents=True)
    (repo / "harness" / "x.py").write_text("# x\n", encoding="utf-8")
    (repo / "agent_workspace" / "t").mkdir(parents=True)
    (repo / "agent_workspace" / "t" / "policy_v1.py").write_text("# p1\n", encoding="utf-8")
    (repo / "iterations" / "t" / "round_01").mkdir(parents=True)
    (repo / "iterations" / "t" / "round_01" / "policy_v1.py").write_text("# frozen\n", encoding="utf-8")
    (repo / "iterations" / "t" / "round_01" / "video_hud.mp4").write_bytes(b"vid")
    (repo / ".git").mkdir()
    (repo / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (repo / "runs" / "t").mkdir(parents=True)
    (repo / "runs" / "t" / "big.bin").write_bytes(b"123")
    (repo / "harness" / "__pycache__").mkdir()
    (repo / "harness" / "__pycache__" / "x.pyc").write_bytes(b"pyc")

    pushed_bytes = {}

    def _fake_push(argv, **kwargs):
        pushed_bytes["tar"] = kwargs.get("input", b"")
        return subprocess.CompletedProcess(argv, 0, stdout=b"", stderr=b"")

    sync_project(repo, RemoteHostConfig(), direction="push", scope="all", runner=_fake_push)
    with tarfile.open(fileobj=io.BytesIO(pushed_bytes["tar"]), mode="r:gz") as tf:
        names = set(tf.getnames())
    assert "harness/x.py" in names
    assert "agent_workspace/t/policy_v1.py" in names
    assert "iterations/t/round_01/policy_v1.py" in names
    assert all("\\" not in n for n in names)
    assert not any(n.startswith((".git", "runs", ".superpowers", ".pytest_cache")) for n in names)
    assert not any("__pycache__" in n or n.endswith(".pyc") or n.endswith("video_hud.mp4") for n in names)

    # Pull with conflicting frozen policy SHA-256 must fail unless force=True
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        data = b"# DIFFERENT FROZEN POLICY\n"
        ti = tarfile.TarInfo(name="iterations/t/round_01/policy_v1.py")
        ti.size = len(data)
        tf.addfile(ti, io.BytesIO(data))
    incoming_tar = buf.getvalue()

    def _fake_pull(argv, **kwargs):
        return subprocess.CompletedProcess(argv, 0, stdout=incoming_tar, stderr=b"")

    with pytest.raises(RuntimeError, match="SHA-256|frozen"):
        sync_project(repo, RemoteHostConfig(), direction="pull", scope="iterations", force=False, runner=_fake_pull)
    assert (repo / "iterations" / "t" / "round_01" / "policy_v1.py").read_text(encoding="utf-8") == "# frozen\n"

    sync_project(repo, RemoteHostConfig(), direction="pull", scope="iterations", force=True, runner=_fake_pull)
    assert (repo / "iterations" / "t" / "round_01" / "policy_v1.py").read_text(encoding="utf-8") == "# DIFFERENT FROZEN POLICY\n"
