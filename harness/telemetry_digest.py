"""Neutral telemetry index and per-phase raw CSV/JSONL splitter.

Splits a monolithic telemetry.json into:
  - telemetry_digest.json: lightweight factual index (meta, perception records,
    runner phase summaries, keyframe paths/timestamps + fallback panel flags,
    and pointers to per-phase raw files) with zero pre-computed domain heuristics.
  - raw/phase_XX_trajectory.csv: compact per-tick (t,x,y,z,speed) table.
  - raw/phase_XX_samples.jsonl: one compact JSON record per monitor sample.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any, Optional

_KEYFRAME_PANEL_TIME_KEYS: tuple[tuple[str, str], ...] = (
    ("phase_start", "phase_start_time_s"),
    ("trigger_sample", "trigger_sample_time_s"),
    ("trigger_deliver", "trigger_deliver_time_s"),
    ("settled", "settled_time_s"),
)

_SUMMARY_SCALAR_KEYS: tuple[str, ...] = (
    "stopped_by",
    "elapsed_s",
    "brake_overshoot_m",
    "num_checks",
    "min_prob",
    "max_prob",
    "oscillation_count",
    "unknown_ratio",
)

_SUMMARY_POSE_KEYS: tuple[str, ...] = (
    "start_pose",
    "trigger_pose",
    "final_pose",
)

_TEMPLATE_FIELD_PREFIXES: tuple[str, ...] = (
    "- 阶段 / phase:",
    "- monitor 看到了什么（p_complete 曲线、震荡、UNKNOWN 比例、遮挡情况）:",
    "- 停止原因 / brake overshoot（m）:",
    "- 最终结果（成功 / 失败表现）:",
    "- 其它观察:",
    "依据:",
    "- 该 monitor 的实测延迟 / 遮挡规律 / 高-低信噪比条件:",
)


def _round_num(value: Any, digits: int = 5) -> Any:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return value
    return round(float(value), digits)


def _round_pose(pose: Any, digits: int = 4) -> Optional[list[float]]:
    if not isinstance(pose, (list, tuple)):
        return None
    out: list[float] = []
    for item in pose:
        if isinstance(item, (int, float)) and not isinstance(item, bool):
            out.append(round(float(item), digits))
    return out if out else None


def has_written_human_notes(feedback_text: str) -> bool:
    """Return True if the operator added notes or ticked checkboxes beyond the default template."""
    if not feedback_text or not feedback_text.strip():
        return False
    if re.search(r"^\s*-\s*\[[xX]\]", feedback_text, flags=re.MULTILINE):
        return True
    for raw_line in feedback_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("> 轮次 Round:"):
            if "___" not in line:
                return True
            continue
        for prefix in _TEMPLATE_FIELD_PREFIXES:
            if line.startswith(prefix):
                rest = line[len(prefix) :].strip()
                if rest:
                    return True
                break
        else:
            # Any non-template free-form content line outside headers/prompts/checkboxes
            if (
                not line.startswith("#")
                and not line.startswith(">")
                and not line.startswith("- [ ]")
            ):
                return True
    return False


def _compact_monitor(monitor: Any) -> dict[str, Any]:
    if not isinstance(monitor, dict):
        return {}
    keep = (
        "name",
        "backend",
        "cameras",
        "resolution",
        "latency_ms",
        "sample_interval_ms",
        "human_timeout_ms",
        "check_timeout_ms",
    )
    return {k: monitor[k] for k in keep if k in monitor}


def _compact_perception(records: Any) -> list[dict[str, Any]]:
    if not isinstance(records, list):
        return []
    out: list[dict[str, Any]] = []
    for rec in records:
        if not isinstance(rec, dict):
            continue
        dets = []
        for det in rec.get("detections") or []:
            if isinstance(det, dict):
                dets.append(
                    {
                        k: (_round_num(det[k], 4) if k == "score" else det[k])
                        for k in ("label", "score", "bbox_xyxy")
                        if k in det
                    }
                )
        anchors = []
        for anc in rec.get("anchors") or []:
            if isinstance(anc, dict):
                anchors.append(
                    {
                        "label": anc.get("label"),
                        "center": _round_pose(anc.get("center"), 4),
                        "top_z": _round_num(anc.get("top_z"), 4),
                        "bottom_z": _round_num(anc.get("bottom_z"), 4),
                        "bbox_size": _round_pose(anc.get("bbox_size"), 4),
                        "confidence": _round_num(anc.get("confidence"), 4),
                        "camera": anc.get("camera"),
                        "on_border": anc.get("on_border"),
                        "valid_depth_ratio": _round_num(anc.get("valid_depth_ratio"), 4),
                        "bbox_xyxy": anc.get("bbox_xyxy"),
                    }
                )
        out.append(
            {
                "query": rec.get("query"),
                "camera": rec.get("camera"),
                "sim_time_s": _round_num(rec.get("sim_time_s"), 4),
                "table_z": _round_num(rec.get("table_z"), 4),
                "image": rec.get("image"),
                "detections": dets,
                "anchors": anchors,
                "error": rec.get("error"),
            }
        )
    return out


def _derive_fallback_frames(keyframe: Optional[str], kf_events: dict[str, Any]) -> list[str]:
    if not keyframe:
        return []
    missing: list[str] = []
    for panel, ts_key in _KEYFRAME_PANEL_TIME_KEYS:
        if kf_events.get(ts_key) is None:
            missing.append(panel)
    return missing


def build_telemetry_digest(round_dir: str | Path, *, write_raw: bool = True) -> dict[str, Any]:
    """Build a neutral telemetry index dict and optionally write compact raw/ CSV & JSONL files."""
    base = Path(round_dir)
    telemetry_path = base / "telemetry.json"
    telemetry = json.loads(telemetry_path.read_text(encoding="utf-8"))

    meta_path = base / "meta.json"
    meta_raw: dict[str, Any] = {}
    if meta_path.exists():
        meta_raw = json.loads(meta_path.read_text(encoding="utf-8"))

    feedback_path = base / "human_feedback.md"
    if feedback_path.exists():
        fb_text = feedback_path.read_text(encoding="utf-8")
        human_feedback = {
            "path": "human_feedback.md",
            "has_written_notes": has_written_human_notes(fb_text),
        }
    else:
        human_feedback = {"path": None, "has_written_notes": False}

    task_success = meta_raw.get("task_success", meta_raw.get("success", telemetry.get("success", False)))
    meta_section = {
        "task": meta_raw.get("task", telemetry.get("task")),
        "seed": meta_raw.get("seed", telemetry.get("seed")),
        "robotwin_seed": meta_raw.get("robotwin_seed"),
        "exp_id": meta_raw.get("exp_id", telemetry.get("exp_id")),
        "policy": meta_raw.get("policy", telemetry.get("policy")),
        "monitor": _compact_monitor(meta_raw.get("monitor", telemetry.get("monitor"))),
        "task_success": bool(task_success),
        "episode_status": meta_raw.get("episode_status"),
        "started": meta_raw.get("started"),
        "error": meta_raw.get("error"),
        "episode_time_s": _round_num(meta_raw.get("episode_time_s"), 4),
        "arm": meta_raw.get("arm"),
    }

    raw_dir = base / "raw"
    phases_out: list[dict[str, Any]] = []
    for phase in telemetry.get("phases") or []:
        if not isinstance(phase, dict):
            continue
        pid = int(phase.get("phase_id", len(phases_out) + 1))
        summary = phase.get("summary") or {}
        kf_events = dict(phase.get("keyframe_events") or {})
        keyframe = phase.get("keyframes")

        trajectory = phase.get("trajectory") or []
        traj_rel: Optional[str] = None
        if trajectory:
            traj_rel = f"raw/phase_{pid:02d}_trajectory.csv"
            if write_raw:
                raw_dir.mkdir(parents=True, exist_ok=True)
                with (base / traj_rel).open("w", encoding="utf-8", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["t", "x", "y", "z", "speed"])
                    for pt in trajectory:
                        ee = pt.get("ee") or [0.0, 0.0, 0.0]
                        writer.writerow(
                            [
                                _round_num(pt.get("t", 0.0), 4),
                                _round_num(ee[0], 5),
                                _round_num(ee[1], 5),
                                _round_num(ee[2], 5),
                                _round_num(pt.get("speed", 0.0), 5),
                            ]
                        )

        samples = phase.get("samples") or []
        samples_rel: Optional[str] = None
        if samples:
            samples_rel = f"raw/phase_{pid:02d}_samples.jsonl"
            if write_raw:
                raw_dir.mkdir(parents=True, exist_ok=True)
                with (base / samples_rel).open("w", encoding="utf-8") as f:
                    for sample in samples:
                        f.write(json.dumps(sample, ensure_ascii=False, separators=(",", ":")) + "\n")

        entry: dict[str, Any] = {
            "phase_id": pid,
            "phase_name": phase.get("phase_name"),
            "kind": phase.get("kind"),
            "until": phase.get("until"),
            "abort_if": phase.get("abort_if"),
            "start_time_s": _round_num(phase.get("start_time_s"), 4),
        }
        for key in _SUMMARY_SCALAR_KEYS:
            if key in summary:
                entry[key] = _round_num(summary[key], 6)
        for key in _SUMMARY_POSE_KEYS:
            if key in summary:
                entry[key] = _round_pose(summary[key], 4)

        entry["keyframe"] = keyframe
        entry["keyframe_events"] = {k: _round_num(v, 4) for k, v in kf_events.items()}
        entry["fallback_frames"] = _derive_fallback_frames(keyframe, kf_events)
        entry["trajectory_file"] = traj_rel
        entry["trajectory_points"] = len(trajectory)
        entry["samples_file"] = samples_rel
        entry["samples_count"] = len(samples)
        phases_out.append(entry)

    return {
        "schema_version": 1,
        "meta": meta_section,
        "perception": _compact_perception(telemetry.get("perception")),
        "phases": phases_out,
        "human_feedback": human_feedback,
    }


def _dump_compact_json(data: dict[str, Any]) -> str:
    # Compact valid JSON: one line per phase / perception record to minimize whitespace tokens while staying readable.
    lines = ["{"]
    items = list(data.items())
    for idx, (key, val) in enumerate(items):
        comma = "," if idx < len(items) - 1 else ""
        if isinstance(val, list) and val and all(isinstance(x, dict) for x in val):
            lines.append(f'  "{key}": [')
            for j, elem in enumerate(val):
                elem_comma = "," if j < len(val) - 1 else ""
                lines.append("    " + json.dumps(elem, ensure_ascii=False, separators=(",", ":")) + elem_comma)
            lines.append(f"  ]{comma}")
        else:
            lines.append(f'  "{key}": ' + json.dumps(val, ensure_ascii=False, separators=(",", ":")) + comma)
    lines.append("}")
    return "\n".join(lines) + "\n"


def write_telemetry_digest(round_dir: str | Path) -> Path:
    """Generate telemetry_digest.json and raw/ files inside round_dir."""
    base = Path(round_dir)
    digest = build_telemetry_digest(base, write_raw=True)
    out_path = base / "telemetry_digest.json"
    out_path.write_text(_dump_compact_json(digest), encoding="utf-8")
    return out_path
