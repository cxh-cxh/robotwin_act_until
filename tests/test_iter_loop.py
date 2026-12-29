import json
from pathlib import Path

import pytest

from harness.agent_backends import AgentRunResult, AgentUsage
from harness.iter_loop import (
    cmd_collect,
    cmd_iterate,
    cmd_propose,
    cmd_run_round,
    run_cli,
)
from harness.iter_transport import sha256_file

VALID_POLICY_V1 = """\"\"\"Valid v1 policy.\"\"\"
from harness.primitives import PolicyContext


def run_policy(ctx: PolicyContext, task_info: dict) -> None:
    pass
"""

VALID_POLICY_V2 = """\"\"\"Valid v2 policy.\"\"\"
from harness.primitives import PolicyContext


def run_policy(ctx: PolicyContext, task_info: dict) -> None:
    ctx.select_arm("right")
"""

INVALID_POLICY = """import torch
from harness.primitives import PolicyContext


def run_policy(ctx: PolicyContext, task_info: dict) -> None:
    pass
"""


def _init_repo(tmp_path: Path, task: str = "place_empty_cup") -> Path:
    repo = tmp_path / "repo"
    ws = repo / "agent_workspace" / task
    ws.mkdir(parents=True)
    (ws / "TASK.md").write_text(f"# Task: {task}\n", encoding="utf-8")
    (ws / "API.md").write_text("# Policy API\n", encoding="utf-8")
    (ws / "feedback_profile.md").write_text("# Feedback profile\n", encoding="utf-8")
    (ws / "initial_frame.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (ws / "policy_v0.py").write_text(VALID_POLICY_V1, encoding="utf-8")
    return repo


class _FakeTransport:
    def __init__(self, *, status_map=None, collect_meta=None):
        self.status_map = dict(status_map or {})
        self.collect_meta = collect_meta
        self.launched: list[dict] = []
        self.collected: list[dict] = []

    def ensure_workspace(self, task: str, seed: int = 0):
        return None

    def launch_round(self, **kwargs):
        self.launched.append(dict(kwargs))
        return {
            "status": "awaiting_human_start",
            "tmux": f"rt_{kwargs['exp_id']}",
            "log": f"/remote/logs/{kwargs['exp_id']}.log",
            "source_run": f"/remote/runs/{kwargs['task']}/{kwargs['exp_id']}",
        }

    def check_round_status(self, round_meta: dict) -> str:
        return self.status_map.get(round_meta["exp_id"], str(round_meta.get("status", "prepared")))

    def collect_round(self, round_meta: dict, round_dir: Path):
        self.collected.append(dict(round_meta))
        meta = dict(
            self.collect_meta
            or {
                "task": round_meta["task"],
                "seed": round_meta["seed"],
                "exp_id": round_meta["exp_id"],
                "policy": f"agent_workspace/{round_meta['task']}/{round_meta['program']}",
                "task_success": False,
                "success": False,
                "episode_status": "ok",
                "started": True,
                "error": None,
                "arm": "right",
                "episode_time_s": 6.5,
                "num_phases": 4,
            }
        )
        (round_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        (round_dir / "telemetry_digest.json").write_text(json.dumps({"meta": meta, "phases": []}), encoding="utf-8")
        return {
            "meta": meta,
            "video_path": f"/remote/runs/{round_meta['task']}/{round_meta['exp_id']}/video_hud.mp4",
            "digest": "telemetry_digest.json",
            "source_run": f"/remote/runs/{round_meta['task']}/{round_meta['exp_id']}",
        }


def test_propose_round1_validates_freezes_snapshot_and_records_token_usage(tmp_path):
    repo = _init_repo(tmp_path)

    def _fake_backend(backend, sandbox, **kwargs):
        (sandbox.out_dir / "policy_next.py").write_text(VALID_POLICY_V1, encoding="utf-8")
        (sandbox.out_dir / "proposal.json").write_text(
            json.dumps(
                {
                    "hypothesis": "Initial closed-loop grasp and place.",
                    "target_stage": "all",
                    "expected_observable": "lift and place",
                    "seed_mode": "next_seed",
                    "no_code_change": False,
                }
            ),
            encoding="utf-8",
        )
        return AgentRunResult(
            exit_code=0,
            usage=AgentUsage(backend=backend, model="gpt-5", calls=1, input_tokens=900, cached_tokens=100, output_tokens=200, total_tokens=1200, cost_usd=0.01, duration_s=3.0),
            raw_trace='{"type":"message_end"}\n',
            stderr="",
        )

    info = cmd_propose(repo, "place_empty_cup", backend="pi", model="gpt-5", backend_runner=_fake_backend)
    assert info["round"] == 1
    ws_pol = repo / "agent_workspace" / "place_empty_cup" / "policy_v1.py"
    frozen_pol = repo / "iterations" / "place_empty_cup" / "round_01" / "policy_v1.py"
    assert ws_pol.exists() and frozen_pol.exists()
    assert sha256_file(ws_pol) == sha256_file(frozen_pol)

    rmeta = json.loads((repo / "iterations" / "place_empty_cup" / "round_01" / "round.json").read_text(encoding="utf-8"))
    assert rmeta["status"] == "prepared"
    assert rmeta["program"] == "policy_v1.py"
    assert rmeta["agent_usage"]["total_tokens"] == 1200
    assert (repo / "iterations" / "place_empty_cup" / "round_01" / "agent_trace.jsonl").exists()
    assert (repo / "iterations" / "place_empty_cup" / "README.md").exists()


def test_propose_retries_once_on_ast_error_and_sums_tokens(tmp_path):
    repo = _init_repo(tmp_path)
    calls = {"n": 0}

    def _fake_backend(backend, sandbox, **kwargs):
        calls["n"] += 1
        code = INVALID_POLICY if calls["n"] == 1 else VALID_POLICY_V1
        (sandbox.out_dir / "policy_next.py").write_text(code, encoding="utf-8")
        (sandbox.out_dir / "proposal.json").write_text(
            json.dumps({"hypothesis": "h", "target_stage": "s", "expected_observable": "o", "seed_mode": "next_seed", "no_code_change": False}),
            encoding="utf-8",
        )
        return AgentRunResult(
            exit_code=0,
            usage=AgentUsage(backend=backend, calls=1, input_tokens=300, output_tokens=100, total_tokens=400, cost_usd=0.005, duration_s=1.0),
            raw_trace=f'{{"call":{calls["n"]}}}\n',
            stderr="",
        )

    cmd_propose(repo, "place_empty_cup", backend="pi", backend_runner=_fake_backend)
    assert calls["n"] == 2
    rmeta = json.loads((repo / "iterations" / "place_empty_cup" / "round_01" / "round.json").read_text(encoding="utf-8"))
    assert rmeta["agent_usage"]["calls"] == 2
    assert rmeta["agent_usage"]["total_tokens"] == 800


def test_propose_leaves_workspace_untouched_if_retry_still_fails(tmp_path):
    repo = _init_repo(tmp_path)

    def _always_bad(backend, sandbox, **kwargs):
        (sandbox.out_dir / "policy_next.py").write_text(INVALID_POLICY, encoding="utf-8")
        (sandbox.out_dir / "proposal.json").write_text(
            json.dumps({"hypothesis": "h", "target_stage": "s", "expected_observable": "o", "seed_mode": "next_seed", "no_code_change": False}),
            encoding="utf-8",
        )
        return AgentRunResult(exit_code=0, usage=AgentUsage(backend=backend, calls=1, total_tokens=100), raw_trace="", stderr="")

    with pytest.raises(RuntimeError, match="validation"):
        cmd_propose(repo, "place_empty_cup", backend="pi", backend_runner=_always_bad)
    assert not (repo / "agent_workspace" / "place_empty_cup" / "policy_v1.py").exists()
    assert not (repo / "iterations" / "place_empty_cup" / "round_01").exists()


def test_propose_no_code_change_reuses_previous_policy_version_and_filename(tmp_path):
    repo = _init_repo(tmp_path)
    r1 = repo / "iterations" / "place_empty_cup" / "round_01"
    r1.mkdir(parents=True)
    (repo / "agent_workspace" / "place_empty_cup" / "policy_v1.py").write_text(VALID_POLICY_V1, encoding="utf-8")
    (r1 / "policy_v1.py").write_text(VALID_POLICY_V1, encoding="utf-8")
    (r1 / "round.json").write_text(
        json.dumps({"task": "place_empty_cup", "round": 1, "program": "policy_v1.py", "program_sha256": sha256_file(r1 / "policy_v1.py"), "seed": 1, "status": "completed", "success": False}),
        encoding="utf-8",
    )

    def _no_change_backend(backend, sandbox, **kwargs):
        (sandbox.out_dir / "observations.md").write_text("# Round 1 obs\n", encoding="utf-8")
        (sandbox.out_dir / "proposal.json").write_text(
            json.dumps({"hypothesis": "Replay same policy on new seed", "target_stage": "all", "expected_observable": "repeatability", "seed_mode": "next_seed", "no_code_change": True}),
            encoding="utf-8",
        )
        return AgentRunResult(exit_code=0, usage=AgentUsage(backend=backend, calls=1, total_tokens=200), raw_trace="", stderr="")

    cmd_propose(repo, "place_empty_cup", backend="pi", backend_runner=_no_change_backend)
    assert (r1 / "observations.md").exists()
    r2 = repo / "iterations" / "place_empty_cup" / "round_02"
    assert (r2 / "policy_v1.py").exists()
    assert not (repo / "agent_workspace" / "place_empty_cup" / "policy_v2.py").exists()
    r2_meta = json.loads((r2 / "round.json").read_text(encoding="utf-8"))
    assert r2_meta["program"] == "policy_v1.py"
    assert r2_meta["seed"] == 2


def test_iterate_deterministic_unseen_seed_confirmation_spends_zero_llm_tokens(tmp_path):
    repo = _init_repo(tmp_path)
    r1 = repo / "iterations" / "place_empty_cup" / "round_01"
    r1.mkdir(parents=True)
    (repo / "agent_workspace" / "place_empty_cup" / "policy_v1.py").write_text(VALID_POLICY_V1, encoding="utf-8")
    (r1 / "policy_v1.py").write_text(VALID_POLICY_V1, encoding="utf-8")
    (r1 / "round.json").write_text(
        json.dumps({"task": "place_empty_cup", "round": 1, "program": "policy_v1.py", "program_sha256": sha256_file(r1 / "policy_v1.py"), "seed": 1, "exp_id": "iter01_v1_seed1", "monitor": "configs/monitor_human_head_only.yaml", "perceive": "configs/perceive_vision.yaml", "status": "completed", "success": True}),
        encoding="utf-8",
    )

    backend_calls = {"n": 0}

    def _should_not_run(*args, **kwargs):
        backend_calls["n"] += 1
        raise AssertionError("LLM backend must not be called for deterministic confirmation")

    transport = _FakeTransport()
    res = cmd_iterate(repo, "place_empty_cup", backend="pi", exec_mode="ssh", transport=transport, backend_runner=_should_not_run)
    assert backend_calls["n"] == 0
    assert res["action"] == "launched_confirmation"
    r2_meta = json.loads((repo / "iterations" / "place_empty_cup" / "round_02" / "round.json").read_text(encoding="utf-8"))
    assert r2_meta["program"] == "policy_v1.py"
    assert r2_meta["seed"] == 2
    assert r2_meta["is_confirmation"] is True
    assert len(transport.launched) == 1

    # Once round_02 also succeeds, iterate stops cleanly with 0 LLM calls
    r2_meta["status"] = "completed"
    r2_meta["success"] = True
    (repo / "iterations" / "place_empty_cup" / "round_02" / "round.json").write_text(json.dumps(r2_meta), encoding="utf-8")
    res2 = cmd_iterate(repo, "place_empty_cup", backend="pi", exec_mode="ssh", transport=transport, backend_runner=_should_not_run)
    assert backend_calls["n"] == 0
    assert res2["action"] == "confirmed_success"


def test_iterate_halts_on_ready_aborted_and_retry_reuses_round_in_place_without_budget_cost(tmp_path):
    repo = _init_repo(tmp_path)
    r1 = repo / "iterations" / "place_empty_cup" / "round_01"
    r1.mkdir(parents=True)
    (repo / "agent_workspace" / "place_empty_cup" / "policy_v1.py").write_text(VALID_POLICY_V1, encoding="utf-8")
    (r1 / "policy_v1.py").write_text(VALID_POLICY_V1, encoding="utf-8")
    (r1 / "round.json").write_text(
        json.dumps({"task": "place_empty_cup", "round": 1, "program": "policy_v1.py", "program_sha256": sha256_file(r1 / "policy_v1.py"), "seed": 1, "exp_id": "iter01_v1_seed1", "monitor": "configs/monitor_human_head_only.yaml", "perceive": "configs/perceive_vision.yaml", "status": "awaiting_human_start"}),
        encoding="utf-8",
    )

    transport = _FakeTransport(
        status_map={"iter01_v1_seed1": "finished"},
        collect_meta={
            "task": "place_empty_cup",
            "seed": 1,
            "exp_id": "iter01_v1_seed1",
            "policy": "agent_workspace/place_empty_cup/policy_v1.py",
            "task_success": False,
            "success": False,
            "episode_status": "ready_aborted",
            "started": False,
            "error": None,
            "arm": None,
            "episode_time_s": 0.0,
            "num_phases": 0,
        },
    )
    cmd_collect(repo, "place_empty_cup", round_num=1, transport=transport)
    r1_meta = json.loads((r1 / "round.json").read_text(encoding="utf-8"))
    assert r1_meta["status"] == "ready_aborted"

    # iterate must halt, NOT auto-relaunch
    res = cmd_iterate(repo, "place_empty_cup", backend="pi", exec_mode="ssh", transport=transport)
    assert res["action"] == "halted_non_executed"
    assert len(transport.launched) == 0

    # run-round --retry reuses round_01 in place with _r2 exp_id suffix and preserves failed_attempts
    cmd_run_round(repo, "place_empty_cup", round_num=1, retry=True, transport=transport)
    r1_meta_after = json.loads((r1 / "round.json").read_text(encoding="utf-8"))
    assert r1_meta_after["exp_id"] == "iter01_v1_seed1_r2"
    assert len(r1_meta_after["failed_attempts"]) == 1
    assert r1_meta_after["failed_attempts"][0]["exp_id"] == "iter01_v1_seed1"
    assert r1_meta_after["failed_attempts"][0]["status"] == "ready_aborted"
    assert len(transport.launched) == 1


def test_iterate_resumes_existing_round02_awaiting_human_start(tmp_path):
    repo = _init_repo(tmp_path)
    for rnum, prog, status in ((1, "policy_v1.py", "completed"), (2, "policy_v2.py", "awaiting_human_start")):
        rdir = repo / "iterations" / "place_empty_cup" / f"round_{rnum:02d}"
        rdir.mkdir(parents=True)
        code = VALID_POLICY_V1 if rnum == 1 else VALID_POLICY_V2
        (repo / "agent_workspace" / "place_empty_cup" / prog).write_text(code, encoding="utf-8")
        (rdir / prog).write_text(code, encoding="utf-8")
        meta = {
            "task": "place_empty_cup",
            "round": rnum,
            "program": prog,
            "program_sha256": sha256_file(rdir / prog),
            "seed": 1,
            "exp_id": f"iter0{rnum}_coarse_head_seed1",
            "monitor": "configs/monitor_human_head_only.yaml",
            "perceive": "configs/perceive_vision.yaml",
            "status": status,
        }
        if status == "completed":
            meta["success"] = False
            (rdir / "observations.md").write_text("# r1 obs\n", encoding="utf-8")
        (rdir / "round.json").write_text(json.dumps(meta), encoding="utf-8")

    # Still awaiting human start -> stops cleanly without launching or calling LLM
    t_wait = _FakeTransport(status_map={"iter02_coarse_head_seed1": "awaiting_human_start"})
    res_wait = cmd_iterate(repo, "place_empty_cup", backend="pi", exec_mode="ssh", transport=t_wait)
    assert res_wait["action"] == "awaiting_human_start"
    assert len(t_wait.launched) == 0

    # Once finished -> collects round_02, runs propose for round_03, launches round_03
    t_done = _FakeTransport(status_map={"iter02_coarse_head_seed1": "finished"})

    def _fake_v3(backend, sandbox, **kwargs):
        (sandbox.out_dir / "observations.md").write_text("# r2 obs\n", encoding="utf-8")
        (sandbox.out_dir / "policy_next.py").write_text(VALID_POLICY_V2, encoding="utf-8")
        (sandbox.out_dir / "proposal.json").write_text(
            json.dumps({"hypothesis": "v3 change", "target_stage": "place", "expected_observable": "aligned", "seed_mode": "next_seed", "no_code_change": False}),
            encoding="utf-8",
        )
        return AgentRunResult(exit_code=0, usage=AgentUsage(backend=backend, calls=1, total_tokens=500), raw_trace="", stderr="")

    res_adv = cmd_iterate(repo, "place_empty_cup", backend="pi", exec_mode="ssh", transport=t_done, backend_runner=_fake_v3)
    assert res_adv["action"] == "launched_round"
    assert res_adv["round"] == 3
    assert (repo / "iterations" / "place_empty_cup" / "round_02" / "observations.md").exists()
    assert (repo / "iterations" / "place_empty_cup" / "round_03" / "policy_v3.py").exists()
    assert len(t_done.launched) == 1
    assert run_cli(["--help"]) == 0


def test_propose_rejects_no_code_change_on_round1_and_string_bool_and_nonzero_exit_atomically(tmp_path):
    repo = _init_repo(tmp_path)

    # (a) no_code_change=True on round 1 -> rejected without creating round_01/
    def _bad_no_change(backend, sandbox, **kwargs):
        (sandbox.out_dir / "proposal.json").write_text(
            json.dumps({"hypothesis": "h", "target_stage": "s", "expected_observable": "o", "seed_mode": "next_seed", "no_code_change": True}),
            encoding="utf-8",
        )
        return AgentRunResult(exit_code=0, usage=AgentUsage(backend=backend, calls=1, total_tokens=10), raw_trace="", stderr="")

    with pytest.raises(RuntimeError, match="validation"):
        cmd_propose(repo, "place_empty_cup", backend="pi", backend_runner=_bad_no_change)
    assert not (repo / "iterations" / "place_empty_cup" / "round_01").exists()

    # (b) string "false" for no_code_change -> rejected (must be boolean)
    def _str_bool(backend, sandbox, **kwargs):
        (sandbox.out_dir / "policy_next.py").write_text(VALID_POLICY_V1, encoding="utf-8")
        (sandbox.out_dir / "proposal.json").write_text(
            json.dumps({"hypothesis": "h", "target_stage": "s", "expected_observable": "o", "seed_mode": "next_seed", "no_code_change": "false"}),
            encoding="utf-8",
        )
        return AgentRunResult(exit_code=0, usage=AgentUsage(backend=backend, calls=1, total_tokens=10), raw_trace="", stderr="")

    with pytest.raises(RuntimeError, match="validation"):
        cmd_propose(repo, "place_empty_cup", backend="pi", backend_runner=_str_bool)

    # (c) non-zero backend exit code -> rejected even if files exist
    def _nonzero_exit(backend, sandbox, **kwargs):
        (sandbox.out_dir / "policy_next.py").write_text(VALID_POLICY_V1, encoding="utf-8")
        (sandbox.out_dir / "proposal.json").write_text(
            json.dumps({"hypothesis": "h", "target_stage": "s", "expected_observable": "o", "seed_mode": "next_seed", "no_code_change": False}),
            encoding="utf-8",
        )
        return AgentRunResult(exit_code=1, usage=AgentUsage(backend=backend, calls=1, total_tokens=10), raw_trace="", stderr="crash")

    with pytest.raises(RuntimeError, match="validation"):
        cmd_propose(repo, "place_empty_cup", backend="pi", backend_runner=_nonzero_exit)
    assert not (repo / "iterations" / "place_empty_cup" / "round_01").exists()


def test_run_round_refuses_already_active_awaiting_human_start(tmp_path):
    repo = _init_repo(tmp_path)
    r1 = repo / "iterations" / "place_empty_cup" / "round_01"
    r1.mkdir(parents=True)
    (r1 / "policy_v1.py").write_text(VALID_POLICY_V1, encoding="utf-8")
    (r1 / "round.json").write_text(
        json.dumps({"task": "place_empty_cup", "round": 1, "program": "policy_v1.py", "program_sha256": sha256_file(r1 / "policy_v1.py"), "seed": 1, "exp_id": "e1", "status": "awaiting_human_start"}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="already active|awaiting_human_start"):
        cmd_run_round(repo, "place_empty_cup", round_num=1, transport=_FakeTransport())
