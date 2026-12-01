"""Runtime backing for the earbud CASE-HANDOVER perception primitives (YAM-abc).

Fourth PARTS library (2026-09-05): the BIMANUAL sub-task that precedes the
inserts — RIGHT arm grasps the closed charging case from the table, hands it
to the LEFT arm, the LEFT arm holds it, the RIGHT arm opens the lid. 14-D
state + 14-D residual (both arms). Same injection contract as the sibling
primitives modules (names keep the vials protocol; case semantics).

Task facts (78 teleop demos, recordings/earbuds + airpods_*, 30 Hz):
- RIGHT closes on the case at t~7.7 s; link_6 at the grasp x[0.41,0.44]
  y[0.17,0.21] z[0.128,0.138] (table height, right base frame); the gripper
  is open (0.79-0.96) 1 s before and parks at 0.22-0.36 on the case.
- LEFT closes on the case 3-9 s after the right (handover) at link_6
  x[0.20,0.32] y[-0.20,-0.10] z[0.25,0.31] (left base frame); its width
  parks at 0.14-0.56 early, ~0.12 once settled.
- RIGHT releases 3-16 s after the left close, opens the lid, then goes for
  bud 1 ~22 s (p90 29 s) after the case grasp.
"""

from __future__ import annotations

import numpy as np

TABLE_Z = 0.13            # link_6 height at the table (right base frame; demo grasp z)

# Right gripper closed on the CASE (demo park 0.22-0.36).
CASE_GRASP_W_MIN = 0.05
CASE_GRASP_W_MAX = 0.45
# Left gripper holding the case (demo 0.12-0.56).
LEFT_HOLD_W_MIN = 0.04
LEFT_HOLD_W_MAX = 0.70
RIGHT_OPEN_W = 0.70       # right gripper open (pre-grasp / released)
LEFT_OPEN_W = 0.85        # left gripper open (nothing held)


def gripper_width(obs, side: str = "right") -> float:
    return float(np.asarray(obs[side]["gripper_pos"]).reshape(-1)[0])


def contact_load(obs, side: str = "right") -> float:
    eff = np.asarray(obs[side].get("joint_eff", []), dtype=float).reshape(-1)
    if eff.size >= 7:
        return float(abs(eff[6]))
    return -1.0


def ee_xyz(obs, side: str = "right"):
    """[x, y, z] of link_6 in the arm's own base frame (FK-injected ee_pose)."""
    p = np.asarray(obs[side]["ee_pose"], dtype=float).reshape(-1)
    return p[4:7] if p.size >= 7 else None


def ee_z(obs, side: str = "right") -> float:
    return float(np.asarray(obs[side]["ee_pose"]).reshape(-1)[6])


def joint_speed(obs, side: str = "left") -> float:
    """L2 norm of the arm's 6 joint velocities (rad/s); inf if unavailable."""
    v = np.asarray(obs[side].get("joint_vel", []), dtype=float).reshape(-1)[:6]
    if v.size < 6 or not np.all(np.isfinite(v)):
        return float("inf")
    return float(np.linalg.norm(v))


def table_height_z() -> float:
    return TABLE_Z


def vial_visible(obs, side: str = "right") -> bool:
    return True              # fail-open hook; the initial (case) lane is the real watch


def gripper_holding(obs, side: str = "right") -> bool:
    """Case plausibly held by `side`: width in that arm's case band."""
    w = gripper_width(obs, side)
    if side == "left":
        return LEFT_HOLD_W_MIN <= w <= LEFT_HOLD_W_MAX
    return CASE_GRASP_W_MIN <= w <= CASE_GRASP_W_MAX


def _default_detect_vial(rgb, cam: str = "default"):
    return None


def primitives_dict(table_z: float | None = None, vial_visible_fn=None, detect_vial_fn=None,
                    release_check_fn=None, held_check_fn=None, confirm_detect_fn=None,
                    insert_check_fn=None, stand_check_fn=None, initial_check_fn=None,
                    heldfast_check_fn=None, side: str = "right") -> dict:
    global TABLE_Z
    if table_z is not None:
        TABLE_Z = float(table_z)
    return {
        "gripper_width": gripper_width,
        "contact_load": contact_load,
        "gripper_holding": gripper_holding,
        "ee_z": ee_z,
        "ee_xyz": ee_xyz,
        "joint_speed": joint_speed,
        "table_height_z": table_height_z,
        "vial_visible": vial_visible_fn or vial_visible,
        "detect_vial": detect_vial_fn or _default_detect_vial,
        "confirm_vial": confirm_detect_fn,
        "release_check": release_check_fn,
        "held_check": held_check_fn,
        "check_inserted": insert_check_fn,
        "check_stand": stand_check_fn,
        # vlm_earbuds initial lane: ONE call over BOTH wrists ->
        # {'held','case_present','case_empty','above_case'}. case_present =
        # "the OPEN case is in the LEFT gripper" = this sub-task's goal.
        "check_initial": initial_check_fn,
        "check_held_fast": heldfast_check_fn,
        "SIDE": side,
        "np": np,
    }
