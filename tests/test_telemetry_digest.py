import csv
import json
import shutil
from pathlib import Path

from harness.telemetry_digest import (
    build_telemetry_digest,
    has_written_human_notes,
    write_telemetry_digest,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
ROUND01_DIR = REPO_ROOT / "iterations" / "place_empty_cup" / "round_01"


def test_write_telemetry_digest_from_real_round01_fixture(tmp_path):
    for name in ("telemetry.json", "meta.json", "human_feedback.md"):
        shutil.copy2(ROUND01_DIR / name, tmp_path / name)

    digest_path = write_telemetry_digest(tmp_path)
    assert digest_path == tmp_path / "telemetry_digest.json"
    assert digest_path.exists()
    assert digest_path.stat().st_size < 10_000

    digest = json.loads(digest_path.read_text(encoding="utf-8"))
    meta = digest["meta"]
    assert meta["task"] == "place_empty_cup"
    assert meta["seed"] == 1
    assert meta["exp_id"] == "iter01_coarse_head_seed1"
    assert meta["task_success"] is False
    assert meta["arm"] == "right"
    assert meta["episode_time_s"] == 9.08

    assert len(digest["perception"]) == 2
    assert {p["query"] for p in digest["perception"]} == {"cup", "coaster"}
    assert all("anchors" in p and "camera" in p and "image" in p for p in digest["perception"])

    assert len(digest["phases"]) == 7
    p1 = digest["phases"][0]
    assert p1["phase_name"] == "approach_target"
    assert p1["fallback_frames"] == ["trigger_sample", "trigger_deliver"]

    p7 = digest["phases"][6]
    assert p7["phase_name"] == "descend_to_place"
    assert p7["stopped_by"] == "abort"
    assert p7["keyframe"] == "keyframes/phase_07_descend_to_place.png"
    assert p7["keyframe_events"]["trigger_sample_time_s"] == 8.84
    assert p7["fallback_frames"] == []
    assert p7["trajectory_file"] == "raw/phase_07_trajectory.csv"
    assert p7["trajectory_points"] > 0
    assert p7["samples_file"] == "raw/phase_07_samples.jsonl"
    assert p7["samples_count"] == 9

    # Strict neutrality: zero pre-computed domain heuristics or cherry-picked images
    for forbidden in ("ee_to_anchor_xy_mm", "recommended_images", "sample_to_deliver_disp_mm"):
        assert forbidden not in digest
        for phase in digest["phases"]:
            assert forbidden not in phase

    csv_path = tmp_path / p7["trajectory_file"]
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["t", "x", "y", "z", "speed"]
    assert len(rows) - 1 == p7["trajectory_points"]

    samples_path = tmp_path / p7["samples_file"]
    sample_lines = [ln for ln in samples_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(sample_lines) == 9
    assert json.loads(sample_lines[-1])["status"] == "abort"

    assert digest["human_feedback"] == {"path": "human_feedback.md", "has_written_notes": False}


def test_has_written_human_notes_distinguishes_template_vs_notes():
    template = (ROUND01_DIR / "human_feedback.md").read_text(encoding="utf-8")
    assert has_written_human_notes(template) is False

    with_bullet = template.replace("- 其它观察:", "- 其它观察: cup shifted right")
    assert has_written_human_notes(with_bullet) is True

    with_checkbox = template.replace("- [ ] 路径/物理错", "- [x] 路径/物理错")
    assert has_written_human_notes(with_checkbox) is True


def test_build_telemetry_digest_handles_empty_phases_and_missing_meta(tmp_path):
    (tmp_path / "telemetry.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "task": "demo_task",
                "seed": 0,
                "exp_id": "demo_exp",
                "policy": "policy_v1.py",
                "monitor": {"name": "human_head"},
                "success": False,
                "probe_history": [],
                "perception": [],
                "phases": [],
            }
        ),
        encoding="utf-8",
    )
    digest = build_telemetry_digest(tmp_path, write_raw=True)
    assert digest["meta"]["task"] == "demo_task"
    assert digest["meta"]["task_success"] is False
    assert digest["phases"] == []
    assert digest["human_feedback"] == {"path": None, "has_written_notes": False}
    assert not (tmp_path / "raw").exists()
