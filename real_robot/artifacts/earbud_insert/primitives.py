"""Runtime backing for the earbud-insert perception primitives (YAM-abc).

Third PARTS library (2026-08-14) — fully disjoint from lego_grasp/vials at
runtime. Same injection contract as the sibling primitives modules; primitive
names keep the protocol (detect_vial, vial_visible, check_stand, ...) with
earbud/case semantics.

Task facts (7 demos, recordings/airpods_subtask, 60 Hz; loop runs 30 Hz):
- The RIGHT arm enters ALREADY HOLDING the left earbud: width 0.114-0.177,
  link_6 hover x[0.159,0.207] y[0.162,0.207] z[0.369,0.417]; releases (opens
  to 0.52-0.79) at z 0.364-0.458 after seating the bud.
- The LEFT arm statically HOLDS the OPEN charging case (gripper 0.15-0.20,
  effort 0.4-0.85) — the case is elevated; there is no table_z geometry here.
"""

from __future__ import annotations

import numpy as np

TABLE_Z = 0.0            # unused (case is held in the air); kept for the glue

# Earbud-on-FlexPoint held band (demo-measured hover widths 0.114-0.177).
HELD_WIDTH_MIN = 0.08
HELD_WIDTH_MAX = 0.30
RELEASED_WIDTH = 0.50    # crossing UP through this from the held band = release


def gripper_width(obs, side: str = "right") -> float:
    return float(np.asarray(obs[side]["gripper_pos"]).reshape(-1)[0])


def contact_load(obs, side: str = "right") -> float:
    eff = np.asarray(obs[side].get("joint_eff", []), dtype=float).reshape(-1)
    if eff.size >= 7:
        return float(abs(eff[6]))
    return -1.0


def ee_z(obs, side: str = "right") -> float:
    return float(np.asarray(obs[side]["ee_pose"]).reshape(-1)[6])


def table_height_z() -> float:
    return TABLE_Z


def vial_visible(obs, side: str = "right") -> bool:
    return True              # fail-open hook; the CASE lane is the real watch


def gripper_holding(obs, side: str = "right") -> bool:
    """Earbud plausibly held: width in the demo hover band. The image clench
    lane is the authority (user rule: images confirm everything); this is
    timing only."""
    w = gripper_width(obs, side)
    return HELD_WIDTH_MIN <= w <= HELD_WIDTH_MAX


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
        "table_height_z": table_height_z,
        "vial_visible": vial_visible_fn or vial_visible,
        "detect_vial": detect_vial_fn or _default_detect_vial,
        "confirm_vial": confirm_detect_fn,
        "release_check": release_check_fn,
        "held_check": held_check_fn,
        "check_inserted": insert_check_fn,
        "check_stand": stand_check_fn,
        # vlm_earbuds (2026-08-14): ONE VLM call over BOTH wrists ->
        # {'held','case_present','case_empty','above_case'} — the case-watch,
        # liveness, and entry-veto authority for this task.
        "check_initial": initial_check_fn,
        # FAST single-right-frame held-confirm (dry-run 3: the VLA grasped
        # the CASE and proprio-only entry fired) — the entry's mandatory
        # image gate, event-keyed per candidate grasp.
        "check_held_fast": heldfast_check_fn,
        "SIDE": side,
        "np": np,
    }
