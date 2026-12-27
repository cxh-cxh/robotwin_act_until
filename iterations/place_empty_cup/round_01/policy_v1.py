"""Policy v1 for place_empty_cup (pure RGB-D vision, round 1).

Perception uses only the head camera frame (RGB + depth + calibration -> world_points); there is no
simulator object-state access. The cup is found as the tall bluish above-table component; the coaster
as the flat, non-blue, above-table disk. The active arm is chosen from the visually estimated cup side.

Act: approach above the visually estimated cup centre, descend under human monitor feedback until the
fingers are around the rim, close, lift, verify the lift; carry to above the visually estimated coaster
centre, lower under monitor feedback until the cup is seated, release, retreat, and verify placement.
"""
import numpy as np

from harness.primitives import PolicyContext
from harness.schemas import Pose3D, Translate


# --------------------------------------------------------------------------- pure RGB-D perception


def _connected_components(mask):
    """4/8-connected components of a small boolean mask (pure numpy + Python, no external CV lib)."""
    h, w = mask.shape
    seen = np.zeros((h, w), dtype=bool)
    comps = []
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if seen[y0, x0]:
            continue
        stack = [(y0, x0)]
        seen[y0, x0] = True
        pixels = []
        while stack:
            y, x = stack.pop()
            pixels.append((y, x))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < h and 0 <= xx < w and mask[yy, xx] and not seen[yy, xx]:
                        seen[yy, xx] = True
                        stack.append((yy, xx))
        comps.append(pixels)
    return comps


def _component_stats(frame, pixels, table_z):
    pix = np.asarray(pixels, dtype=np.int32)
    pts = frame.world_points[pix[:, 0], pix[:, 1]]
    rgb = frame.rgb[pix[:, 0], pix[:, 1]].astype(np.float32)
    z = pts[:, 2]
    h = z - table_z
    top = pts[h >= h.max() - 0.02]
    xy = top[:, :2].mean(axis=0)
    blue = float((rgb[:, 2] - rgb[:, 0]).mean())
    return {
        "n": int(len(pixels)),
        "x": float(xy[0]),
        "y": float(xy[1]),
        "top_z": float(table_z + h.max()),
        "max_h": float(h.max()),
        "mean_h": float(h.mean()),
        "dx": float(pts[:, 0].max() - pts[:, 0].min()),
        "dy": float(pts[:, 1].max() - pts[:, 1].min()),
        "blue": blue,
    }


def _estimate_table_z(frame):
    pts = frame.world_points.reshape(-1, 3)
    dep = frame.depth_m.reshape(-1)
    valid = (dep > 0.05) & np.isfinite(pts).all(axis=1)
    p = pts[valid]
    # broad working volume around the robot; excludes far wall/background points (z is vertical)
    p = p[
        (np.abs(p[:, 0]) < 0.75)
        & (p[:, 1] > -0.55)
        & (p[:, 1] < 0.45)
        & (p[:, 2] > 0.2)
        & (p[:, 2] < 1.4)
    ]
    if len(p) < 100:
        raise RuntimeError("visual detection failed: too few valid depth points for table plane")
    z = p[:, 2]
    edges = np.arange(0.2, 1.4 + 0.004, 0.004)
    counts, edges = np.histogram(z, bins=edges)
    peak = int(np.argmax(counts))
    z_peak = 0.5 * (edges[peak] + edges[peak + 1])
    near = z[np.abs(z - z_peak) < 0.012]
    return float(np.median(near))


def _detect_scene(frame):
    """Return {'table_z', 'cup': {'x','y','top_z','max_h'}, 'coaster': {'x','y','top_z','max_h'}}."""
    world = frame.world_points
    dep = frame.depth_m
    rgb = frame.rgb.astype(np.float32)
    valid = (dep > 0.05) & np.isfinite(world).all(axis=2)
    x = world[..., 0]
    y = world[..., 1]
    z = world[..., 2]
    table_z = _estimate_table_z(frame)
    roi = valid & (np.abs(x) < 0.75) & (y > -0.55) & (y < 0.45)

    # ---- cup: tall bluish above-table component ----
    blueness = rgb[..., 2] - rgb[..., 0]
    blue = valid & (blueness > 8.0) & (rgb[..., 2] > 50.0)
    cup_mask = roi & blue & (z > table_z + 0.012) & (z < table_z + 0.18)
    cup = None
    for pixels in _connected_components(cup_mask):
        if len(pixels) < 10:
            continue
        st = _component_stats(frame, pixels, table_z)
        if st["max_h"] >= 0.025 and max(st["dx"], st["dy"]) <= 0.20:
            if cup is None or (st["max_h"] * np.sqrt(st["n"])) > (cup["max_h"] * np.sqrt(cup["n"])):
                cup = st

    # fallback if colour is unreliable: tallest non-flat above-table component in the working volume
    if cup is None:
        tall_mask = roi & (z > table_z + 0.012) & (z < table_z + 0.17)
        for pixels in _connected_components(tall_mask):
            if len(pixels) < 25:
                continue
            st = _component_stats(frame, pixels, table_z)
            if st["max_h"] >= 0.045 and 0.03 <= max(st["dx"], st["dy"]) <= 0.18 and st["mean_h"] >= 0.02:
                if cup is None or st["max_h"] > cup["max_h"]:
                    cup = st

    if cup is None:
        raise RuntimeError("visual detection failed: cup not found in head RGB-D frame")

    # ---- coaster: flat, non-blue, above-table disk, away from the cup ----
    dist_cup = np.hypot(x - cup["x"], y - cup["y"])
    flat_mask = (
        roi
        & (~blue)
        & (dist_cup > 0.06)
        & (z > table_z + 0.004)
        & (z < table_z + 0.045)
    )
    coaster = None
    for pixels in _connected_components(flat_mask):
        if len(pixels) < 60:
            continue
        st = _component_stats(frame, pixels, table_z)
        diam = max(st["dx"], st["dy"])
        if 0.045 <= diam <= 0.18 and st["max_h"] <= 0.045 and 0.004 <= st["max_h"]:
            if coaster is None or st["n"] > coaster["n"]:
                coaster = st
    if coaster is None:
        raise RuntimeError("visual detection failed: coaster not found in head RGB-D frame")

    return {"table_z": table_z, "cup": cup, "coaster": coaster}


# --------------------------------------------------------------------------- policy


def _orientation_kwargs(pose):
    if pose.quat is not None:
        return {"quat": pose.quat}
    return {"roll": pose.roll, "pitch": pose.pitch, "yaw": pose.yaw}


def run_policy(ctx: PolicyContext, task_info: dict) -> None:
    frame = ctx.get_camera_frame("head_camera")
    scene = _detect_scene(frame)
    cup = scene["cup"]
    coaster = scene["coaster"]

    # choose the active arm from the visually estimated cup position (world x side)
    ctx.select_arm("right" if cup["x"] > 0.0 else "left")
    ee0 = ctx.get_ee_pose()
    orient = _orientation_kwargs(ee0)

    # ---- grasp ----
    approach_z = max(ee0.z, cup["top_z"] + 0.20)
    ctx.move_to(
        Pose3D(cup["x"], cup["y"], approach_z, **orient),
        speed=0.25,
        phase_name="approach_above_cup",
    )
    ctx.act_until(
        Translate(axis="down", max_dist=0.16),
        until="the gripper fingers are around the cup rim",
        abort_if="the cup has been tipped over or pushed away",
        speed=0.06,
        timeout_s=8.0,
        phase_name="descend_to_grasp",
    )
    grasp_pose = ctx.get_ee_pose()
    ctx.set_gripper(0.0, phase_name="close_gripper")
    ctx.move_relative(dz=0.05, speed=0.08, phase_name="lift_cup")
    if not ctx.require("the cup is lifted off the table", phase_name="verify_lift"):
        ctx.set_gripper(1.0, phase_name="reopen_after_failed_lift")
        ctx.move_relative(dz=0.08, speed=0.12, phase_name="retreat_after_failed_lift")
        return

    # ---- place ----
    ee1 = ctx.get_ee_pose()
    travel_z = max(ee1.z, grasp_pose.z + 0.09)
    ctx.move_to(
        Pose3D(coaster["x"], coaster["y"], travel_z, **orient),
        speed=0.20,
        phase_name="move_above_coaster",
    )
    ctx.act_until(
        Translate(axis="down", max_dist=0.16),
        until="the cup is seated on the coaster",
        abort_if="the cup has slipped out of the gripper",
        speed=0.05,
        timeout_s=8.0,
        phase_name="descend_to_place",
    )
    ctx.set_gripper(1.0, phase_name="open_gripper")
    ctx.move_relative(dz=0.08, speed=0.10, phase_name="retreat")
    ctx.require("the cup is resting on the coaster", phase_name="verify_place")
