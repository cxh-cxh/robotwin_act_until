"""Pluggable stateless coding-agent CLI backends (pi default; codex & opencode optional).

Each invocation starts a fresh, skill-free, history-free subprocess inside the
isolated per-round sandbox and parses normalized token/cost accounting from JSONL stdout.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from .iter_sandbox import SandboxBundle

SUPPORTED_BACKENDS = ("pi", "codex", "opencode")
_PI_GUARD_PATH = Path(__file__).resolve().parent / "pi_path_guard.ts"


@dataclass
class AgentUsage:
    backend: str
    model: Optional[str] = None
    provider: Optional[str] = None
    calls: int = 1
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    duration_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def merge(self, other: "AgentUsage") -> "AgentUsage":
        return AgentUsage(
            backend=self.backend,
            model=self.model or other.model,
            provider=self.provider or other.provider,
            calls=self.calls + other.calls,
            input_tokens=self.input_tokens + other.input_tokens,
            cached_tokens=self.cached_tokens + other.cached_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            cost_usd=round(self.cost_usd + other.cost_usd, 8),
            duration_s=round(self.duration_s + other.duration_s, 4),
        )


@dataclass
class AgentRunResult:
    exit_code: int
    usage: AgentUsage
    raw_trace: str
    stderr: str
    warnings: list[str] = field(default_factory=list)


def _as_int(val: Any) -> int:
    try:
        return int(val or 0)
    except (TypeError, ValueError):
        return 0


def _as_float(val: Any) -> float:
    try:
        return float(val or 0.0)
    except (TypeError, ValueError):
        return 0.0


def parse_usage_from_jsonl(
    backend: str,
    raw_stdout: str,
    *,
    model: Optional[str] = None,
    provider: Optional[str] = None,
    duration_s: float = 0.0,
) -> AgentUsage:
    """Parse cumulative token and cost metrics from a CLI backend's JSONL stdout stream."""
    inp = 0
    cached = 0
    out = 0
    total = 0
    cost = 0.0

    for line in (raw_stdout or "").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(ev, dict):
            continue

        ev_type = str(ev.get("type", ""))
        if backend == "pi":
            msg = ev.get("message") if isinstance(ev.get("message"), dict) else {}
            usage = msg.get("usage") if isinstance(msg.get("usage"), dict) else ev.get("usage")
            # Count only message_end (avoid double-counting turn_end / message_start which repeat the same usage)
            if isinstance(usage, dict) and ev_type == "message_end":
                i_tok = _as_int(usage.get("input") or usage.get("input_tokens"))
                c_tok = _as_int(usage.get("cacheRead") or usage.get("cached_input_tokens"))
                o_tok = _as_int(usage.get("output") or usage.get("output_tokens"))
                t_tok = _as_int(usage.get("totalTokens") or usage.get("total_tokens")) or (i_tok + c_tok + o_tok)
                inp += i_tok
                cached += c_tok
                out += o_tok
                total += t_tok
                c_obj = usage.get("cost")
                if isinstance(c_obj, dict):
                    cost += _as_float(c_obj.get("total"))
                elif c_obj is not None:
                    cost += _as_float(c_obj)
        elif backend == "codex":
            usage = ev.get("usage") if isinstance(ev.get("usage"), dict) else None
            if usage and ev_type in ("turn.completed", "response.completed"):
                i_tok = _as_int(usage.get("input_tokens"))
                c_tok = _as_int(usage.get("cached_input_tokens"))
                o_tok = _as_int(usage.get("output_tokens"))
                inp += i_tok
                cached += c_tok
                out += o_tok
                total += _as_int(usage.get("total_tokens")) or (i_tok + o_tok)
        elif backend == "opencode":
            if ev_type == "step_finish":
                tokens = ev.get("tokens") if isinstance(ev.get("tokens"), dict) else {}
                i_tok = _as_int(tokens.get("input"))
                o_tok = _as_int(tokens.get("output"))
                cache = tokens.get("cache") if isinstance(tokens.get("cache"), dict) else {}
                c_tok = _as_int(cache.get("read"))
                t_tok = _as_int(tokens.get("total")) or (i_tok + c_tok + o_tok)
                inp += i_tok
                cached += c_tok
                out += o_tok
                total += t_tok
                cost += _as_float(ev.get("cost"))

    if total == 0 and (inp or out):
        total = inp + out

    return AgentUsage(
        backend=backend,
        model=model,
        provider=provider,
        calls=1,
        input_tokens=inp,
        cached_tokens=cached,
        output_tokens=out,
        total_tokens=total,
        cost_usd=round(cost, 8),
        duration_s=round(float(duration_s), 4),
    )


def build_backend_invocation(
    backend: str,
    sandbox: SandboxBundle,
    *,
    model: Optional[str] = None,
    provider: Optional[str] = None,
    prompt_override: Optional[str] = None,
    extra_env: Optional[dict[str, str]] = None,
) -> tuple[list[str], dict[str, str], list[str], list[Path]]:
    """Construct stateless, isolated CLI argv + env for the chosen backend."""
    name = str(backend).strip().lower()
    if name not in SUPPORTED_BACKENDS:
        raise ValueError(f"Unsupported backend {backend!r}; expected one of {SUPPORTED_BACKENDS}")

    env = dict(os.environ)
    if extra_env:
        env.update(extra_env)

    warnings: list[str] = []
    cleanup_paths: list[Path] = []
    user_prompt = prompt_override if prompt_override is not None else sandbox.user_prompt
    sandbox_root_str = str(sandbox.root.resolve())

    if name == "pi":
        env["ROBOTWIN_SANDBOX_ROOT"] = sandbox_root_str
        argv = [
            "pi",
            "--no-session",
            "--no-skills",
            "--no-extensions",
            "--no-prompt-templates",
            "--tools",
            "read,write,edit",
            "--mode",
            "json",
            "--system-prompt",
            sandbox.system_prompt,
            "-e",
            str(_PI_GUARD_PATH.resolve()),
        ]
        if provider:
            argv.extend(["--provider", provider])
        if model:
            argv.extend(["--model", model])
        argv.extend(["-p", user_prompt])
        return argv, env, warnings, cleanup_paths

    if name == "codex":
        warnings.append(
            "codex exec --sandbox workspace-write restricts host writes to the sandbox but does not chroot host reads; "
            "use the default 'pi' backend for strict blind anti-leakage runs."
        )
        combined = f"{sandbox.system_prompt}\n\n{user_prompt}"
        argv = [
            "codex",
            "exec",
            "--ephemeral",
            "--ignore-user-config",
            "--ignore-rules",
            "-c",
            "skills.bundled.enabled=false",
            "--sandbox",
            "workspace-write",
            "--skip-git-repo-check",
            "--cd",
            sandbox_root_str,
            "--json",
        ]
        if model:
            argv.extend(["--model", model])
        argv.append(combined)
        return argv, env, warnings, cleanup_paths

    # opencode
    warnings.append(
        "opencode backend uses config-level tool/directory denials without an OS-level read chroot; "
        "use the default 'pi' backend for strict blind anti-leakage runs."
    )
    cfg_dir = Path(tempfile.mkdtemp(prefix="rt_oc_cfgdir_"))
    cfg_fd, cfg_name = tempfile.mkstemp(prefix="rt_oc_cfg_", suffix=".json")
    os.close(cfg_fd)
    cfg_file = Path(cfg_name)
    cfg_payload = {
        "$schema": "https://opencode.ai/config.json",
        "permission": {
            "bash": "deny",
            "skill": "deny",
            "webfetch": "deny",
            "external_directory": "deny",
        },
    }
    cfg_file.write_text(json.dumps(cfg_payload, indent=2), encoding="utf-8")
    cleanup_paths.extend([cfg_file, cfg_dir])

    env["OPENCODE_DISABLE_PROJECT_CONFIG"] = "true"
    env["OPENCODE_DISABLE_CLAUDE_CODE_SKILLS"] = "true"
    env["OPENCODE_DISABLE_DEFAULT_PLUGINS"] = "true"
    env["OPENCODE_CONFIG_DIR"] = str(cfg_dir)
    env["OPENCODE_CONFIG"] = str(cfg_file)

    combined = f"{sandbox.system_prompt}\n\n{user_prompt}"
    argv = ["opencode", "run", "--format", "json"]
    if model:
        argv.extend(["--model", model])
    argv.append(combined)
    return argv, env, warnings, cleanup_paths


def run_agent_backend(
    backend: str,
    sandbox: SandboxBundle,
    *,
    model: Optional[str] = None,
    provider: Optional[str] = None,
    prompt_override: Optional[str] = None,
    timeout_s: int = 600,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> AgentRunResult:
    """Invoke a stateless coding agent CLI inside sandbox and return parsed usage + trace."""
    argv, env, warnings, cleanup_paths = build_backend_invocation(
        backend,
        sandbox,
        model=model,
        provider=provider,
        prompt_override=prompt_override,
    )
    resolved_exe = shutil.which(argv[0])
    if resolved_exe:
        argv = [resolved_exe, *argv[1:]]
    t0 = time.monotonic()
    try:
        proc = runner(
            argv,
            cwd=str(sandbox.root.resolve()),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            encoding="utf-8",
            errors="replace",
        )
    finally:
        for p in cleanup_paths:
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            else:
                p.unlink(missing_ok=True)

    duration_s = time.monotonic() - t0
    stdout = proc.stdout or ""
    stderr = proc.stderr or ""
    usage = parse_usage_from_jsonl(
        str(backend).strip().lower(),
        stdout,
        model=model,
        provider=provider,
        duration_s=duration_s,
    )
    return AgentRunResult(
        exit_code=int(proc.returncode),
        usage=usage,
        raw_trace=stdout,
        stderr=stderr,
        warnings=warnings,
    )
