"""Runtime backing for the lego-grasp perception primitives (YAM-abc station).

Same injection contract as the other task artifacts (limb's vials_artifacts
factories exec the authored classes with this namespace), but every calibration
is LEGO + FlexPoint: the vial numbers are invalid here — a held 2x4 brick reads
gripper_pos 0.009-0.011 (across its 15.8 mm width, full close) or ~0.20 (across
the long axis / partial close), i.e. BELOW the vial EMPTY_WIDTH (0.010) and
outside the vial held band [0.02, 0.15].

Primitive names keep the vial-era protocol (detect_vial, vial_visible, ...) —
they are the names the authored classes and the limb glue reference; semantics
are "lego brick" throughout.
"""

from __future__ import annotations

import numpy as np

# Calibrated 2026-08-10 from demos 225004/ep0002-0003 via limb's own FK
# (pinocchio link_6, yam.urdf, right-arm base frame): closes at z 0.133-0.139
# with the fingertip (link_6 + 0.1347 m) at the brick. NEVER mix with
# grasp_site/MuJoCo z values (13.5 cm offset).
TABLE_Z = 0.130

# FlexPoint held signature at FULL close (reset carry, cmd 0.0), demo-measured:
# width settles 0.0089-0.0105 (across width) / ~0.20 (across length),
# joint_eff[6] +0.93-1.11 holding vs -0.08 free. Empty full-close baseline is
# UNMEASURED (bring-up gate 2): floor 0.006 + the effort gate cover it.
HELD_WIDTH_MIN = 0.006
HELD_WIDTH_MAX = 0.55
LOAD_HOLD = 0.35


def gripper_width(obs, side: str = "right") -> float:
    return float(np.asarray(obs[side]["gripper_pos"]).reshape(-1)[0])


def contact_load(obs, side: str = "right") -> float:
    """FlexPoint gripper motor effort |joint_eff[6]| — the held-vs-empty signal
    at FULL close only (demo: 0.93-1.11 holding, -0.08 free). At the policy's
    partial close (~0.2) it does NOT separate (eval 222505) — callers must not
    use it as a success signal during RL rollouts. -1.0 = signal unavailable."""
    eff = np.asarray(obs[side].get("joint_eff", []), dtype=float).reshape(-1)
    if eff.size >= 7:
        return float(abs(eff[6]))
    return -1.0


def ee_z(obs, side: str = "right") -> float:
    """link_6 height (m), arm-base frame: ee_pose = [qw,qx,qy,qz, x,y,z]."""
    return float(np.asarray(obs[side]["ee_pose"]).reshape(-1)[6])


def table_height_z() -> float:
    return TABLE_Z


def vial_visible(obs, side: str = "right") -> bool:
    """Coarse 'a lego is visible' cue (fail-open True). Backed by the SAM3
    detector when injected (backend sam3_lego)."""
    return True


def gripper_holding(obs, side: str = "right") -> bool:
    """Is the gripper plausibly holding a lego? VALID ONLY under a full-close
    command (the reset's carry: cmd 0.0) — at the policy's partial close both
    width and effort track the command with or without a brick (eval 222505),
    so RL-phase success is image-confirmed instead (verifiers.py).

    Width in the held band proves SOMETHING is between the fins (empty full
    close collapses toward ~0.00); the effort gate rejects the ambiguous
    0.05-0.55 zone when the width alone can't tell (partial-close widths)."""
    w = gripper_width(obs, side)
    load = contact_load(obs, side)
    if not (HELD_WIDTH_MIN <= w <= HELD_WIDTH_MAX):
        return False
    if w <= 0.05:                     # full-close-on-brick band: width is decisive
        return True if load < 0.0 else bool(load >= 0.10)
    # 0.05-0.55: long-axis holds (~0.20) live here, but so do empty partial
    # closes — the effort gate is mandatory (unavailable effort -> NOT held;
    # a wrong "not held" costs one harmless brick drop, a wrong "held" wedges
    # the reset carrying nothing).
    return bool(load >= LOAD_HOLD)


def _default_detect_vial(rgb, cam: str = "default"):
    """No detector wired -> unknown (None). Overridden by the SAM3 backend."""
    return None


def primitives_dict(table_z: float | None = None, vial_visible_fn=None, detect_vial_fn=None,
                    release_check_fn=None, held_check_fn=None, confirm_detect_fn=None,
                    insert_check_fn=None, stand_check_fn=None, side: str = "right") -> dict:
    """Bundle for injection — same signature as the other artifact bundles (the limb glue calls
    this positionally-by-keyword). release_check stays None-able: the lego reset
    releases on proprio (a brick 1 cm up cannot tip; no metric backend needed)."""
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
        "SIDE": side,
        "np": np,
    }
