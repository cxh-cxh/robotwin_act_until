"""Dual-host execution transport (local on agilex-1 vs SSH from Windows) and safe tar-over-SSH sync."""
from __future__ import annotations

import hashlib
import io
import json
import os
import posixpath
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import yaml

from .telemetry_digest import write_telemetry_digest

_SYNC_SCOPES: dict[str, tuple[str, ...]] = {
    "code": ("harness", "configs", "demos", "docs", "services", "tests", "pyproject.toml", "AGENTS.md"),
    "iterations": ("agent_workspace", "iterations"),
    "all": (
        "harness",
        "configs",
        "demos",
        "docs",
        "services",
        "tests",
        "pyproject.toml",
        "AGENTS.md",
        "agent_workspace",
        "iterations",
    ),
}

_EXCLUDED_PARTS = {".git", "runs", "__pycache__", ".pytest_cache", ".superpowers"}
_EXCLUDED_SUFFIXES = (".pyc", ".pyo")
_EXCLUDED_NAMES = {"video_hud.mp4"}
_FROZEN_POLICY_RE = re.compile(r"^iterations/[^/]+/round_\d+/policy_v\d+\.py$")

_ARCHIVE_FILES = ("meta.json", "telemetry.json", "human_feedback.md", "initial_frame.png")
_ARCHIVE_DIRS = ("keyframes", "perception")


@dataclass
class RemoteHostConfig:
    host: str = "agilex@agilex-1"
    remote_root: str = "/home/agilex/robotwin_act_until"
    conda_env: str = "RoboTwin"
    conda_sh: str = "~/miniconda3/etc/profile.d/conda.sh"
    perceive_url: str = "http://127.0.0.1:8765/detect"
    display: str = ":0"

    @classmethod
    def from_yaml(cls, path: str | Path) -> "RemoteHostConfig":
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify_archive_meta(round_meta: dict[str, Any], run_meta: dict[str, Any]) -> None:
    """Ensure archived meta.json belongs to round_meta before accepting results."""
    if round_meta.get("task") and run_meta.get("task") != round_meta["task"]:
        raise ValueError(f"meta.json task mismatch: expected {round_meta['task']!r}, got {run_meta.get('task')!r}")
    if round_meta.get("seed") is not None and int(run_meta.get("seed", -999999)) != int(round_meta["seed"]):
        raise ValueError(f"meta.json seed mismatch: expected {round_meta['seed']!r}, got {run_meta.get('seed')!r}")
    if round_meta.get("exp_id") and run_meta.get("exp_id") != round_meta["exp_id"]:
        raise ValueError(f"meta.json exp_id mismatch: expected {round_meta['exp_id']!r}, got {run_meta.get('exp_id')!r}")

    expected_prog = round_meta.get("program")
    actual_policy = run_meta.get("policy")
    if expected_prog and actual_policy:
        actual_name = Path(str(actual_policy).replace("\\", "/")).name
        if actual_name != expected_prog:
            raise ValueError(f"meta.json policy mismatch: expected {expected_prog!r}, got {actual_name!r}")

    expected_mon = round_meta.get("monitor")
    if expected_mon:
        expected_stem = Path(str(expected_mon).replace("\\", "/")).stem
        actual_mon_path = run_meta.get("monitor_config_path")
        actual_mon_name = (run_meta.get("monitor") or {}).get("name") if isinstance(run_meta.get("monitor"), dict) else None
        actual_stem = Path(str(actual_mon_path).replace("\\", "/")).stem if actual_mon_path else actual_mon_name
        if actual_stem and actual_stem != expected_stem:
            raise ValueError(f"meta.json monitor mismatch: expected {expected_stem!r}, got {actual_stem!r}")


def _copy_run_bundle_local(src_run_dir: Path, dst_round_dir: Path) -> Optional[str]:
    dst_round_dir.mkdir(parents=True, exist_ok=True)
    for fname in _ARCHIVE_FILES:
        src = src_run_dir / fname
        if src.exists():
            shutil.copy2(src, dst_round_dir / fname)
    for dname in _ARCHIVE_DIRS:
        src = src_run_dir / dname
        if src.is_dir():
            shutil.copytree(src, dst_round_dir / dname, dirs_exist_ok=True)
    video_path = src_run_dir / "video_hud.mp4"
    return str(video_path) if video_path.exists() else None


class LocalTransport:
    """Runs RoboTwin episodes directly on the RoboTwin host (agilex-1)."""

    def __init__(
        self,
        repo_root: str | Path,
        *,
        perceive_url: str = "http://127.0.0.1:8765/detect",
        display: str = ":0",
        runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    ):
        self.repo_root = Path(repo_root).resolve()
        self.perceive_url = perceive_url
        self.display = display
        self._runner = runner

    def check_perceive_server(self) -> bool:
        try:
            req = urllib.request.Request(self.perceive_url, method="GET")
            with urllib.request.urlopen(req, timeout=2.0):
                return True
        except urllib.error.HTTPError as exc:
            # BaseHTTPRequestHandler without do_GET returns 501; 405/400/404/200 also prove server is listening
            return exc.code in (200, 400, 404, 405, 501)
        except Exception:
            return False

    def ensure_workspace(self, task: str, seed: int = 0) -> Path:
        ws = self.repo_root / "agent_workspace" / task
        if (ws / "TASK.md").exists() and (ws / "API.md").exists():
            return ws
        env = dict(os.environ)
        env["ROBOTWIN_CAMERA_MONITOR"] = "0"
        proc = self._runner(
            [sys.executable, "-m", "harness.runner", "prepare-workspace", "--task", task, "--seed", str(seed)],
            cwd=str(self.repo_root),
            env=env,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"prepare-workspace failed: {proc.stderr or proc.stdout}")
        return ws

    def launch_round(
        self,
        *,
        task: str,
        policy_rel: str,
        monitor: str,
        perceive: str,
        seed: int,
        exp_id: str,
        tmux_name: Optional[str] = None,
    ) -> dict[str, Any]:
        if not self.check_perceive_server():
            raise RuntimeError(
                f"Perception server not reachable at {self.perceive_url}. "
                "Start services/perceive_server.py in a separate session before running."
            )
        env = dict(os.environ)
        env.setdefault("DISPLAY", self.display)
        env["ROBOTWIN_VIEWER"] = "0"
        argv = [
            sys.executable,
            "-m",
            "harness.runner",
            "run",
            "--task",
            task,
            "--policy",
            policy_rel,
            "--monitor",
            monitor,
            "--perceive",
            perceive,
            "--seed",
            str(seed),
            "--exp-id",
            exp_id,
            "--human-ready-gate",
        ]
        proc = self._runner(argv, cwd=str(self.repo_root), env=env)
        run_dir = self.repo_root / "runs" / task / exp_id
        has_meta = (run_dir / "meta.json").exists()
        return {
            "status": "completed_uncollected" if (proc.returncode == 0 or has_meta) else "infra_error",
            "exit_code": int(proc.returncode),
            "source_run": str(run_dir),
        }

    def check_round_status(self, round_meta: dict[str, Any]) -> str:
        task = round_meta["task"]
        exp_id = round_meta["exp_id"]
        run_dir = self.repo_root / "runs" / task / exp_id
        if (run_dir / "meta.json").exists():
            return "finished"
        return str(round_meta.get("status", "prepared"))

    def collect_round(self, round_meta: dict[str, Any], round_dir: str | Path) -> dict[str, Any]:
        task = round_meta["task"]
        exp_id = round_meta["exp_id"]
        src_run_dir = self.repo_root / "runs" / task / exp_id
        meta_path = src_run_dir / "meta.json"
        if not meta_path.exists():
            raise RuntimeError(f"Run meta.json not found at {meta_path}")
        run_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        verify_archive_meta(round_meta, run_meta)

        dst_dir = Path(round_dir)
        video_path = _copy_run_bundle_local(src_run_dir, dst_dir)
        digest_path = None
        if (dst_dir / "telemetry.json").exists():
            digest_path = write_telemetry_digest(dst_dir)
        return {
            "meta": run_meta,
            "video_path": video_path,
            "digest": digest_path.name if digest_path else None,
            "source_run": str(src_run_dir),
        }


class SSHTransport:
    """Runs RoboTwin episodes on agilex-1 deterministically over SSH from local Windows."""

    def __init__(
        self,
        repo_root: str | Path,
        remote: Optional[RemoteHostConfig] = None,
        *,
        runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
        ready_poll_timeout_s: float = 30.0,
        ready_poll_interval_s: float = 1.0,
    ):
        self.repo_root = Path(repo_root).resolve()
        self.remote = remote or RemoteHostConfig()
        self._runner = runner
        self.ready_poll_timeout_s = float(ready_poll_timeout_s)
        self.ready_poll_interval_s = float(ready_poll_interval_s)

    def _ssh(self, remote_cmd: str, *, binary: bool = False, input_bytes: Optional[bytes] = None) -> subprocess.CompletedProcess:
        argv = ["ssh", "-o", "BatchMode=yes", self.remote.host, remote_cmd]
        if binary:
            return self._runner(argv, input=input_bytes, capture_output=True)
        return self._runner(argv, capture_output=True, text=True, encoding="utf-8", errors="replace")

    def check_perceive_server(self) -> bool:
        py = (
            "import sys, urllib.request, urllib.error\n"
            "url = sys.argv[1]\n"
            "try:\n"
            "    urllib.request.urlopen(url, timeout=2)\n"
            "    print('OK')\n"
            "except urllib.error.HTTPError as e:\n"
            "    print('OK' if e.code in (200, 400, 404, 405, 501) else 'FAIL')\n"
            "except Exception:\n"
            "    print('FAIL')\n"
        )
        proc = self._ssh(f"python3 -c {shlex.quote(py)} {shlex.quote(self.remote.perceive_url)}")
        return proc.returncode == 0 and "OK" in (proc.stdout or "")

    def ensure_workspace(self, task: str, seed: int = 0) -> Path:
        ws = self.repo_root / "agent_workspace" / task
        if (ws / "TASK.md").exists() and (ws / "API.md").exists():
            return ws
        cmd = (
            f"cd {shlex.quote(self.remote.remote_root)} && "
            f"source {self.remote.conda_sh} && conda activate {shlex.quote(self.remote.conda_env)} && "
            f"ROBOTWIN_CAMERA_MONITOR=0 python -m harness.runner prepare-workspace --task {shlex.quote(task)} --seed {int(seed)}"
        )
        proc = self._ssh(f"bash -lc {shlex.quote(cmd)}")
        if proc.returncode != 0:
            raise RuntimeError(f"Remote prepare-workspace failed: {proc.stderr or proc.stdout}")
        # Pull newly prepared workspace files back
        remote_ws = posixpath.join("agent_workspace", task)
        tar_proc = self._ssh(
            f"tar -czf - -C {shlex.quote(self.remote.remote_root)} {shlex.quote(remote_ws)}",
            binary=True,
        )
        if tar_proc.returncode != 0:
            raise RuntimeError(f"Failed to pull prepared workspace: {tar_proc.stderr}")
        _extract_tar_bytes(tar_proc.stdout, self.repo_root, force=True)
        return ws

    def _check_not_busy(self, tmux_name: str) -> None:
        cmd = (
            f"if tmux has-session -t {shlex.quote(tmux_name)} 2>/dev/null "
            f"|| pgrep -f 'harness\\.runner run' >/dev/null 2>&1; then echo BUSY; else echo FREE; fi"
        )
        proc = self._ssh(cmd)
        if proc.returncode != 0 or "BUSY" in (proc.stdout or ""):
            raise RuntimeError(
                f"Remote host {self.remote.host} is busy (existing tmux {tmux_name!r} or active harness.runner process)."
            )

    def launch_round(
        self,
        *,
        task: str,
        policy_rel: str,
        monitor: str,
        perceive: str,
        seed: int,
        exp_id: str,
        tmux_name: Optional[str] = None,
    ) -> dict[str, Any]:
        if not self.check_perceive_server():
            raise RuntimeError(
                f"Remote perception server not reachable at {self.remote.perceive_url} on {self.remote.host}."
            )
        session = tmux_name or f"robotwin_{exp_id}"
        self._check_not_busy(session)

        policy_posix = policy_rel.replace("\\", "/")
        local_policy = self.repo_root / policy_rel
        expected_sha = sha256_file(local_policy)
        remote_policy = posixpath.join(self.remote.remote_root, policy_posix)
        remote_dir = posixpath.dirname(remote_policy)

        mkdir_proc = self._ssh(f"mkdir -p {shlex.quote(remote_dir)} {shlex.quote(posixpath.join(self.remote.remote_root, 'runs/pilot_logs'))}")
        if mkdir_proc.returncode != 0:
            raise RuntimeError(f"Failed to prepare remote directories: {mkdir_proc.stderr or mkdir_proc.stdout}")
        scp_proc = self._runner(
            ["scp", "-q", str(local_policy), f"{self.remote.host}:{remote_policy}"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if scp_proc.returncode != 0:
            raise RuntimeError(f"Failed to upload policy via scp: {scp_proc.stderr or scp_proc.stdout}")

        sha_proc = self._ssh(f"sha256sum {shlex.quote(remote_policy)}")
        remote_sha = (sha_proc.stdout or "").strip().split()[0] if (sha_proc.stdout or "").strip() else ""
        if remote_sha != expected_sha:
            raise RuntimeError(f"Uploaded policy SHA-256 mismatch: local={expected_sha} remote={remote_sha}")

        log_path = posixpath.join(self.remote.remote_root, "runs", "pilot_logs", f"{exp_id}.log")
        source_run = posixpath.join(self.remote.remote_root, "runs", task, exp_id)
        inner = (
            f"set -o pipefail && "
            f"cd {shlex.quote(self.remote.remote_root)} && "
            f"source {self.remote.conda_sh} && conda activate {shlex.quote(self.remote.conda_env)} && "
            f"export DISPLAY={shlex.quote(self.remote.display)} ROBOTWIN_VIEWER=0 && "
            f"python -m harness.runner run --task {shlex.quote(task)} --policy {shlex.quote(policy_posix)} "
            f"--monitor {shlex.quote(monitor)} --perceive {shlex.quote(perceive)} "
            f"--seed {int(seed)} --exp-id {shlex.quote(exp_id)} --human-ready-gate "
            f"2>&1 | tee {shlex.quote(log_path)}"
        )
        launch_proc = self._ssh(f"tmux new-session -d -s {shlex.quote(session)} {shlex.quote('bash -lc ' + shlex.quote(inner))}")
        if launch_proc.returncode != 0:
            raise RuntimeError(f"Failed to launch remote tmux session {session!r}: {launch_proc.stderr or launch_proc.stdout}")

        # Poll for [runner] READY marker, tmux exit, or early traceback
        deadline = time.monotonic() + self.ready_poll_timeout_s
        ready_seen = False
        poll_cmd = (
            f"tmux has-session -t {shlex.quote(session)} 2>/dev/null && echo ALIVE=1 || echo ALIVE=0; "
            f"cat {shlex.quote(log_path)} 2>/dev/null || true"
        )
        while time.monotonic() < deadline:
            poll = self._ssh(poll_cmd)
            text = poll.stdout or ""
            if f"[runner] READY exp_id={exp_id}" in text:
                ready_seen = True
                break
            if "Traceback (most recent call last):" in text:
                raise RuntimeError(f"Remote episode failed before READY:\n{text[-1000:]}")
            if "ALIVE=0" in text.splitlines()[:1]:
                raise RuntimeError(f"Remote tmux session {session!r} exited before READY:\n{text[-1000:]}")
            time.sleep(self.ready_poll_interval_s)

        return {
            "status": "awaiting_human_start" if ready_seen else "running",
            "ready_confirmed": ready_seen,
            "tmux": session,
            "log": log_path,
            "source_run": source_run,
        }

    def check_round_status(self, round_meta: dict[str, Any]) -> str:
        task = round_meta["task"]
        exp_id = round_meta["exp_id"]
        tmux_name = round_meta.get("tmux") or f"robotwin_{exp_id}"
        run_dir = posixpath.join(self.remote.remote_root, "runs", task, exp_id)
        cmd = (
            f"test -f {shlex.quote(posixpath.join(run_dir, 'meta.json'))} && echo META=1 || echo META=0; "
            f"tmux has-session -t {shlex.quote(tmux_name)} 2>/dev/null && echo TMUX=1 || echo TMUX=0; "
            f"test -f {shlex.quote(posixpath.join(run_dir, 'initial_frame.png'))} && echo INIT=1 || echo INIT=0"
        )
        proc = self._ssh(cmd)
        if proc.returncode != 0:
            raise RuntimeError(f"SSH status check failed on {self.remote.host}: {proc.stderr or proc.stdout}")
        out = proc.stdout or ""
        has_meta = "META=1" in out
        has_tmux = "TMUX=1" in out
        has_init = "INIT=1" in out
        if has_meta:
            return "finished"
        if has_tmux and has_init:
            return "awaiting_human_start"
        if has_tmux:
            return "running"
        prior = str(round_meta.get("status", "prepared"))
        if prior in ("awaiting_human_start", "running"):
            return "infra_error"
        return prior

    def collect_round(self, round_meta: dict[str, Any], round_dir: str | Path) -> dict[str, Any]:
        status = self.check_round_status(round_meta)
        if status in ("awaiting_human_start", "running"):
            raise RuntimeError(
                f"Remote round {round_meta.get('exp_id')!r} is still {status}; finish or cancel GUI session before collecting."
            )
        if status != "finished":
            raise RuntimeError(f"Remote meta.json not found for {round_meta.get('exp_id')!r} (status={status}).")

        task = round_meta["task"]
        exp_id = round_meta["exp_id"]
        run_dir = posixpath.join(self.remote.remote_root, "runs", task, exp_id)
        tar_cmd = (
            f"cd {shlex.quote(run_dir)} && "
            f"tar -czf - --exclude='video_hud.mp4' ."
        )
        proc = self._ssh(tar_cmd, binary=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Failed to download remote artifacts from {run_dir}: {proc.stderr}")

        # Verify meta.json inside the archive BEFORE touching dst round_dir
        with tarfile.open(fileobj=io.BytesIO(proc.stdout), mode="r:gz") as tf:
            meta_member = None
            for m in tf.getmembers():
                clean = _strip_dot_slash(m.name.replace("\\", "/"))
                if m.isfile() and clean == "meta.json":
                    meta_member = m
                    break
            if meta_member is None:
                raise RuntimeError("Downloaded archive missing meta.json")
            run_meta = json.loads(tf.extractfile(meta_member).read().decode("utf-8"))
        verify_archive_meta(round_meta, run_meta)

        dst_dir = Path(round_dir)
        dst_dir.mkdir(parents=True, exist_ok=True)
        _extract_tar_bytes(proc.stdout, dst_dir, force=True, skip_excluded=True)

        digest_path = None
        if (dst_dir / "telemetry.json").exists():
            digest_path = write_telemetry_digest(dst_dir)

        vid_check = self._ssh(f"test -f {shlex.quote(posixpath.join(run_dir, 'video_hud.mp4'))} && echo YES || echo NO")
        video_path = posixpath.join(run_dir, "video_hud.mp4") if "YES" in (vid_check.stdout or "") else None
        return {
            "meta": run_meta,
            "video_path": video_path,
            "digest": digest_path.name if digest_path else None,
            "source_run": run_dir,
        }


def _is_excluded_rel(rel_posix: str) -> bool:
    parts = [p for p in rel_posix.split("/") if p and p != "."]
    if not parts:
        return True
    if any(p in _EXCLUDED_PARTS for p in parts):
        return True
    name = parts[-1]
    if name in _EXCLUDED_NAMES or name.endswith(_EXCLUDED_SUFFIXES):
        return True
    return False


def _build_sync_tar_bytes(repo_root: Path, scope: str) -> tuple[bytes, int]:
    if scope not in _SYNC_SCOPES:
        raise ValueError(f"Invalid sync scope {scope!r}; expected one of {tuple(_SYNC_SCOPES)}")
    buf = io.BytesIO()
    count = 0
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for entry in _SYNC_SCOPES[scope]:
            target = repo_root / entry
            if not target.exists():
                continue
            if target.is_file():
                rel = target.relative_to(repo_root).as_posix()
                if not _is_excluded_rel(rel):
                    tf.add(target, arcname=rel, recursive=False)
                    count += 1
            elif target.is_dir():
                for path in sorted(target.rglob("*")):
                    if not path.is_file():
                        continue
                    rel = path.relative_to(repo_root).as_posix()
                    if _is_excluded_rel(rel):
                        continue
                    tf.add(path, arcname=rel, recursive=False)
                    count += 1
    return buf.getvalue(), count


def _strip_dot_slash(name: str) -> str:
    clean = name.replace("\\", "/")
    while clean.startswith("./"):
        clean = clean[2:]
    return clean


def _extract_tar_bytes(
    tar_bytes: bytes,
    dest_root: Path,
    *,
    force: bool = False,
    skip_excluded: bool = True,
) -> int:
    dest_resolved = dest_root.resolve()
    files_to_write: list[tuple[Path, bytes]] = []
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            clean = _strip_dot_slash(member.name)
            if (
                not clean
                or clean.startswith("/")
                or ".." in clean.split("/")
                or re.match(r"^[A-Za-z]:", clean)
            ):
                raise RuntimeError(f"Unsafe path in tar archive: {member.name!r}")
            if skip_excluded and _is_excluded_rel(clean):
                continue
            out_path = (dest_resolved / clean).resolve()
            if not out_path.is_relative_to(dest_resolved):
                raise RuntimeError(f"Tar member escapes destination: {member.name!r}")
            data = tf.extractfile(member).read()
            if not force and _FROZEN_POLICY_RE.match(clean) and out_path.exists():
                local_sha = sha256_file(out_path)
                incoming_sha = _sha256_bytes(data)
                if local_sha != incoming_sha:
                    raise RuntimeError(
                        f"Refusing to overwrite frozen policy {clean} with mismatched SHA-256 "
                        f"(local={local_sha[:12]}, incoming={incoming_sha[:12]}). Re-run with --force to override."
                    )
            files_to_write.append((out_path, data))

    for out_path, data in files_to_write:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(data)
    return len(files_to_write)


def sync_project(
    repo_root: str | Path,
    remote: RemoteHostConfig,
    *,
    direction: str,
    scope: str = "all",
    force: bool = False,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> dict[str, Any]:
    """Clean bidirectional tar-over-SSH sync between local Windows and agilex-1."""
    if direction not in ("push", "pull"):
        raise ValueError(f"direction must be 'push' or 'pull', got {direction!r}")
    if scope not in _SYNC_SCOPES:
        raise ValueError(f"scope must be one of {tuple(_SYNC_SCOPES)}, got {scope!r}")

    repo = Path(repo_root).resolve()
    if direction == "push":
        tar_bytes, file_count = _build_sync_tar_bytes(repo, scope)
        if not force and scope in ("iterations", "all"):
            frozen_local: dict[str, str] = {}
            with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tf:
                for member in tf.getmembers():
                    if member.isfile() and _FROZEN_POLICY_RE.match(member.name):
                        frozen_local[member.name] = _sha256_bytes(tf.extractfile(member).read())
            if frozen_local:
                rel_args = " ".join(shlex.quote(p) for p in sorted(frozen_local))
                check_cmd = (
                    f"cd {shlex.quote(remote.remote_root)} 2>/dev/null && "
                    f"for f in {rel_args}; do [ -f \"$f\" ] && sha256sum \"$f\"; done || true"
                )
                chk = runner(
                    ["ssh", "-o", "BatchMode=yes", remote.host, check_cmd],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                if chk.returncode != 0:
                    raise RuntimeError(f"Failed to check remote frozen policies before push: {chk.stderr}")
                for line in (chk.stdout or "").splitlines():
                    parts = line.strip().split(None, 1)
                    if len(parts) == 2:
                        r_sha, r_path = parts[0], _strip_dot_slash(parts[1])
                        if r_path in frozen_local and r_sha != frozen_local[r_path]:
                            raise RuntimeError(
                                f"Refusing to overwrite remote frozen policy {r_path} with mismatched SHA-256 "
                                f"(local={frozen_local[r_path][:12]}, remote={r_sha[:12]}). Re-run with --force to override."
                            )
        remote_cmd = f"mkdir -p {shlex.quote(remote.remote_root)} && tar -xzf - -C {shlex.quote(remote.remote_root)}"
        proc = runner(
            ["ssh", "-o", "BatchMode=yes", remote.host, remote_cmd],
            input=tar_bytes,
            capture_output=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"sync push failed: {proc.stderr}")
        return {"direction": "push", "scope": scope, "files": file_count, "bytes": len(tar_bytes)}

    # pull
    includes = " ".join(shlex.quote(p) for p in _SYNC_SCOPES[scope])
    excludes = " ".join(
        f"--exclude={shlex.quote(pat)}"
        for pat in (".git", "runs", "__pycache__", ".pytest_cache", ".superpowers", "*.pyc", "*.pyo", "video_hud.mp4")
    )
    remote_cmd = (
        f"cd {shlex.quote(remote.remote_root)} && "
        f"existing=$(for p in {includes}; do [ -e \"$p\" ] && echo \"$p\"; done); "
        f"tar -czf - {excludes} $existing"
    )
    proc = runner(
        ["ssh", "-o", "BatchMode=yes", remote.host, remote_cmd],
        capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"sync pull failed: {proc.stderr}")
    written = _extract_tar_bytes(proc.stdout, repo, force=force, skip_excluded=True)
    return {"direction": "pull", "scope": scope, "files": written, "bytes": len(proc.stdout)}
