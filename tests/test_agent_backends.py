import json
import shutil
import subprocess
from pathlib import Path

import pytest

from harness.agent_backends import (
    AgentRunResult,
    AgentUsage,
    build_backend_invocation,
    parse_usage_from_jsonl,
    run_agent_backend,
)
from harness.iter_sandbox import SandboxBundle

REPO_ROOT = Path(__file__).resolve().parent.parent


def _dummy_sandbox(tmp_path: Path) -> SandboxBundle:
    root = tmp_path / "sb"
    out = root / "out"
    out.mkdir(parents=True)
    return SandboxBundle(
        root=root,
        out_dir=out,
        task="place_empty_cup",
        next_round=2,
        needs_observations_for_round=1,
        system_prompt="SYS PROMPT",
        user_prompt="USER PROMPT",
        history_rounds=[1],
    )


def test_build_pi_invocation_enforces_stateless_no_skills_and_path_guard(tmp_path):
    sb = _dummy_sandbox(tmp_path)
    argv, env, warnings, cleanup = build_backend_invocation("pi", sb, model="gpt-5", provider="openai-codex")
    try:
        assert argv[0] == "pi"
        for flag in ("--no-session", "--no-skills", "--no-extensions", "--no-prompt-templates", "--tools", "--mode", "-e", "-p"):
            assert flag in argv
        assert argv[argv.index("--tools") + 1] == "read,write,edit"
        assert argv[argv.index("--mode") + 1] == "json"
        assert argv[argv.index("-e") + 1].endswith("pi_path_guard.ts")
        assert argv[argv.index("--model") + 1] == "gpt-5"
        assert argv[argv.index("--provider") + 1] == "openai-codex"
        assert env["ROBOTWIN_SANDBOX_ROOT"] == str(sb.root.resolve())
        assert warnings == []
    finally:
        for p in cleanup:
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            else:
                p.unlink(missing_ok=True)


def test_build_codex_and_opencode_invocations_isolate_and_warn(tmp_path):
    sb = _dummy_sandbox(tmp_path)

    argv_c, _env_c, warn_c, clean_c = build_backend_invocation("codex", sb, model="o3")
    assert argv_c[:2] == ["codex", "exec"]
    for flag in ("--ephemeral", "--ignore-user-config", "--ignore-rules", "--sandbox", "--skip-git-repo-check", "--cd", "--json"):
        assert flag in argv_c
    assert "skills.bundled.enabled=false" in argv_c
    assert argv_c[argv_c.index("--sandbox") + 1] == "workspace-write"
    assert len(warn_c) >= 1 and "read" in warn_c[0].lower()
    assert clean_c == []

    argv_o, env_o, warn_o, clean_o = build_backend_invocation("opencode", sb, model="openai/gpt-5")
    try:
        assert argv_o[:2] == ["opencode", "run"]
        assert "--format" in argv_o and argv_o[argv_o.index("--format") + 1] == "json"
        assert env_o["OPENCODE_DISABLE_PROJECT_CONFIG"] == "true"
        assert env_o["OPENCODE_DISABLE_CLAUDE_CODE_SKILLS"] == "true"
        assert env_o["OPENCODE_DISABLE_DEFAULT_PLUGINS"] == "true"
        cfg = json.loads(Path(env_o["OPENCODE_CONFIG"]).read_text(encoding="utf-8"))
        assert cfg["permission"]["bash"] == "deny"
        assert cfg["permission"]["skill"] == "deny"
        assert cfg["permission"]["webfetch"] == "deny"
        assert cfg["permission"]["external_directory"] == "deny"
        assert Path(env_o["OPENCODE_CONFIG_DIR"]).is_dir()
        assert len(warn_o) >= 1
    finally:
        for p in clean_o:
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            else:
                p.unlink(missing_ok=True)


def test_parse_usage_from_jsonl_supports_pi_codex_and_opencode():
    pi_trace = "\n".join(
        [
            "not json noise",
            json.dumps({"type": "message_end", "message": {"role": "assistant", "usage": {"input": 1000, "output": 200, "cacheRead": 300, "totalTokens": 1500, "cost": {"total": 0.012}}}}),
            json.dumps({"type": "message_end", "message": {"role": "assistant", "usage": {"input": 500, "output": 100, "cacheRead": 100, "totalTokens": 700, "cost": {"total": 0.006}}}}),
        ]
    )
    u_pi = parse_usage_from_jsonl("pi", pi_trace, model="gpt-5", duration_s=4.2)
    assert u_pi.input_tokens == 1500
    assert u_pi.cached_tokens == 400
    assert u_pi.output_tokens == 300
    assert u_pi.total_tokens == 2200
    assert u_pi.cost_usd == pytest.approx(0.018)

    codex_trace = "\n".join(
        [
            json.dumps({"type": "turn.completed", "usage": {"input_tokens": 800, "cached_input_tokens": 200, "output_tokens": 150}}),
            json.dumps({"type": "turn.completed", "usage": {"input_tokens": 400, "cached_input_tokens": 50, "output_tokens": 50}}),
        ]
    )
    u_cx = parse_usage_from_jsonl("codex", codex_trace, model="o3", duration_s=2.0)
    assert u_cx.input_tokens == 1200
    assert u_cx.cached_tokens == 250
    assert u_cx.output_tokens == 200
    assert u_cx.total_tokens == 1400

    oc_trace = json.dumps(
        {
            "type": "step_finish",
            "tokens": {"input": 1200, "output": 100, "cache": {"read": 300, "write": 0}, "total": 1600},
            "cost": 0.009,
        }
    )
    u_oc = parse_usage_from_jsonl("opencode", oc_trace, model="openai/gpt-5", duration_s=3.0)
    assert u_oc.input_tokens == 1200
    assert u_oc.cached_tokens == 300
    assert u_oc.output_tokens == 100
    assert u_oc.total_tokens == 1600
    assert u_oc.cost_usd == pytest.approx(0.009)


def test_agent_usage_merge_sums_across_retry():
    a = AgentUsage(backend="pi", model="m", provider="p", calls=1, input_tokens=100, cached_tokens=20, output_tokens=30, total_tokens=150, cost_usd=0.01, duration_s=1.5)
    b = AgentUsage(backend="pi", model="m", provider="p", calls=1, input_tokens=50, cached_tokens=10, output_tokens=15, total_tokens=75, cost_usd=0.005, duration_s=0.5)
    m = a.merge(b)
    assert m.calls == 2
    assert m.input_tokens == 150
    assert m.cached_tokens == 30
    assert m.output_tokens == 45
    assert m.total_tokens == 225
    assert m.cost_usd == pytest.approx(0.015)
    assert m.duration_s == pytest.approx(2.0)


def test_run_agent_backend_cleans_up_temp_configs_and_returns_trace(tmp_path):
    sb = _dummy_sandbox(tmp_path)
    seen_cfg_paths: list[Path] = []

    def _fake_run(argv, *, cwd, env, capture_output, text, timeout, encoding, errors):
        seen_cfg_paths.append(Path(env["OPENCODE_CONFIG"]))
        seen_cfg_paths.append(Path(env["OPENCODE_CONFIG_DIR"]))
        assert seen_cfg_paths[0].exists()
        assert seen_cfg_paths[1].is_dir()
        return subprocess.CompletedProcess(
            argv,
            1,
            stdout=json.dumps({"type": "step_finish", "tokens": {"input": 10, "output": 5, "total": 15}, "cost": 0.0}),
            stderr="err",
        )

    res = run_agent_backend("opencode", sb, runner=_fake_run)
    assert isinstance(res, AgentRunResult)
    assert res.exit_code == 1
    assert res.usage.total_tokens == 15
    assert all(not p.exists() for p in seen_cfg_paths)


def test_pi_path_guard_extension_blocks_escapes_and_exposes_query_trajectory(tmp_path):
    guard_path = REPO_ROOT / "harness" / "pi_path_guard.ts"
    assert guard_path.exists()
    text = guard_path.read_text(encoding="utf-8")
    for token in ("ROBOTWIN_SANDBOX_ROOT", "lstatSync", "readlinkSync", "tool_call", "query_trajectory", "out"):
        assert token in text

    # Also verify path-confinement logic directly via Node.js if available
    if shutil.which("node"):
        sb = tmp_path / "sandbox"
        (sb / "history" / "round_01").mkdir(parents=True)
        (sb / "history" / "round_01" / "policy_v1.py").write_text("# ok\n", encoding="utf-8")
        (sb / "out").mkdir(parents=True)
        script = f"""
import {{ pathToFileURL }} from "node:url";
const mod = await import(pathToFileURL({json.dumps(str(guard_path))}).href);
const root = {json.dumps(str(sb))};
const cases = [
  ["../legacy_gt/x.py", "read", false],
  ["/etc/passwd", "read", false],
  ["C:\\\\Windows\\\\win.ini", "read", false],
  ["history/round_01/policy_v1.py", "read", true],
  ["history/round_01/policy_v1.py", "write", false],
  ["out/policy_next.py", "write", true],
  ["out/../history/round_01/policy_v1.py", "write", false],
];
for (const [p, mode, exp] of cases) {{
  const res = mod.checkSandboxPath(root, p, mode);
  if (res.allowed !== exp) {{
    console.error("Mismatch:", p, mode, res, "expected", exp);
    process.exit(1);
  }}
}}
console.log("OK");
"""
        proc = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr + proc.stdout


def test_parse_usage_pi_does_not_double_count_turn_end_and_message_end():
    trace = "\n".join(
        [
            json.dumps({"type": "message_start", "message": {"role": "assistant", "usage": {"input": 1000, "output": 0, "totalTokens": 1000, "cost": {"total": 0.01}}}}),
            json.dumps({"type": "message_end", "message": {"role": "assistant", "usage": {"input": 1000, "output": 200, "cacheRead": 300, "totalTokens": 1500, "cost": {"total": 0.012}}}}),
            json.dumps({"type": "turn_end", "message": {"role": "assistant", "usage": {"input": 1000, "output": 200, "cacheRead": 300, "totalTokens": 1500, "cost": {"total": 0.012}}}}),
        ]
    )
    u = parse_usage_from_jsonl("pi", trace, model="gpt-5")
    assert u.input_tokens == 1000
    assert u.cached_tokens == 300
    assert u.output_tokens == 200
    assert u.total_tokens == 1500
    assert u.cost_usd == pytest.approx(0.012)


def test_run_agent_backend_resolves_windows_cmd_shim_via_which(tmp_path, monkeypatch):
    sb = _dummy_sandbox(tmp_path)
    monkeypatch.setattr(shutil, "which", lambda cmd: r"C:\Users\u\AppData\Roaming\npm\pi.cmd" if cmd == "pi" else None)
    seen = {}

    def _fake_run(argv, **kwargs):
        seen["exe"] = argv[0]
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    run_agent_backend("pi", sb, runner=_fake_run)
    assert seen["exe"] == r"C:\Users\u\AppData\Roaming\npm\pi.cmd"
