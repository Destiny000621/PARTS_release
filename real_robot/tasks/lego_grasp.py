"""Lego grasp sub-task (YAM-abc) — TaskAPI + ArtifactSpecs for the coding agents.

PARTS reference task on the YAM-abc station (FlexPoint grippers, 3x D405, SAM3-only
perception). Supply local expert demonstrations, representative base-policy
failures and station calibration when adapting this authoring contract.
Current behavior: docs/lego_grasp_pipeline.md and the merged limb configuration.
This authoring contract describes the current right-arm example; the dual runtime
owns physical arm selection and routes an equivalent side-bound left artifact.
"""

from __future__ import annotations

import pathlib

from coding_agent.task_api import ArtifactSpec

ART = pathlib.Path(__file__).resolve().parents[1] / "artifacts" / "lego_grasp"

OBS_AND_PRIMITIVES = """\
ROBOT OBSERVATION — the code receives `obs`, a nested dict (limb format, YAM-abc):
  obs["right"]["gripper_pos"]: (1,) float — FlexPoint gripper opening, NORMALIZED [0,1];
      1.0 = open, 0.0 = closed. Full close ON a 2x4 brick (across its 15.8 mm width) settles at
      0.009-0.011; across the long axis ~0.20; empty full close collapses toward ~0.00. The pi0.5
      policy closes to ~0.20-0.26 (PARTIAL) — there width tracks the command with or without a
      brick, so width is NOT a hold signal during RL rollouts.
  obs["right"]["joint_eff"]: (7,) motor-current torque; [6] = the GRIPPER motor. At FULL close:
      +0.93-1.11 holding a brick vs ~-0.08 free — the reliable held signal DURING THE RESET CARRY
      ONLY (at partial close it does not separate either).
  obs["right"]["ee_pose"]: (7,) [qw,qx,qy,qz, x,y,z] — link_6 (pinocchio yam.urdf) in the
      RIGHT-ARM BASE frame. Table plane at z = 0.130; demo closes at z 0.133-0.139.
  obs["right_wrist_camera"|"head_camera"|"left_wrist_camera"]["images"]["rgb"] (+ "rgb_hd").

PRIMITIVES — already injected (also `np` = numpy):
  gripper_width / contact_load / gripper_holding (FULL-CLOSE contexts only) / ee_z /
  table_height_z / vial_visible / detect_vial (SAM3 lego lane: found/bbox/count; every found
  brick counts standing) / held_check (wrist SAM3: {'held': bool} — automatic evidence only).

CAMERA RULE (user 2026-08-10): the RIGHT WRIST camera is primary; consult head_camera and
left_wrist_camera only for corroboration or when the wrist lane has no verdict.
REWARD AUTHORITY: the current training configuration uses human labels. A fresh wrist
held_check and measured lift can supply candidate/shadow evidence but must not override
that label. Automatic evaluation requires image-confirmed stable hold, with elapsed
capture time and attempt identity; proprio alone cannot certify a held brick. Bricks cannot fall over — there is no fallen
taxonomy; the degrading failures are lego-off-table/lost and gripper-below-table.
"""


def verifiers_spec() -> ArtifactSpec:
    return ArtifactSpec(
        name="lego_grasp_verifiers",
        target_file=ART / "verifiers.py",
        goal=("Author the right-arm LEGO grasp + 1 s stable-hold verifier for PARTS. "
              "Implement limb's SubtaskVerifiers protocol. In human training, expose candidate "
              "end evidence and leave the reward to the episode-bound human label. In automatic "
              "evaluation, require fresh wrist images spanning a real second after physical lift; "
              "missing or stale evidence is unknown. Mode handoff and reset are runtime decisions."),
        signature=(
            "class LegoGraspVerifiers:\n"
            "    def __init__(self, side='right', stable_frames=30, lift_m=0.05,\n"
            "                 success_image_confirm=True, fallen_terminates=False, ...): ...\n"
            "    def evaluate(self, obs: dict) -> dict:  # keys: start_ok/success/unrecoverable/\n"
            "        # reason/vial_visible/vial_standing/vial_fallen (protocol names; lego semantics)\n"
            "    # attribute last_grasp_z: link_6 z at the close-attempt rising edge (-> reset place_z)\n"
            "    def _reset(self) -> None:  # clear latched hysteresis (agent calls on episode ends)\n"),
        api_doc=OBS_AND_PRIMITIVES,
        reference_notes=("Demo closes: width settles 0.009-0.011 / eff[6] 0.93-1.11 at full close; "
                         "+5 cm lift ~0.6 s post-close. Eval: partial close 0.20-0.26 carries the "
                         "full empty-transport pantomime — proprio-only success WOULD false-fire "
                         "there; the held_check veto is what blocks it."),
    )


def selector_spec() -> ArtifactSpec:
    return ArtifactSpec(
        name="lego_grasp_selector",
        target_file=ART / "selector.py",
        goal=("Author the VLA->RL entry selector: fire when the open gripper descends into "
              "the table grasp band with a lego confirmed near the "
              "wrist-image center; RL->VLA (inference) on a sustained image-confirmed hold."),
        signature=(
            "class LegoGraspSelector:\n"
            "    def __init__(self, side='right', start_frames=3, success_frames=30, lift_m=0.05,\n"
            "                 center_frac=0.45, approach_z_min=0.0, approach_z_max=0.10,\n"
            "                 region=None, strict_wrist=True, ...): ...\n"
            "    def select(self, obs: dict, mode: str) -> str | None  # 'rl' | 'vla' | None\n"),
        api_doc=OBS_AND_PRIMITIVES,
        reference_notes=("Current dual LEGO configurations disable XY pickup regions. "
                         "Use current executable VLA motion to choose the active physical arm; "
                         "the task selector qualifies the target. A separate background bin must "
                         "not veto a table LEGO: compare target/bin geometry from the same frame. "
                         "Current entry width is 0.45; use live merged config, not old defaults."),
    )


def reset_spec() -> ArtifactSpec:
    return ArtifactSpec(
        name="lego_grasp_reset",
        target_file=ART / "reset_policy.py",
        goal=("Author the training success reset: after the human labels the grasp successful, "
              "lower the selected arm in place, preserve the accepted grip until near its recorded "
              "table grasp height, release the LEGO back to the table, then reopen to 1.0. "
              "Failure reopens and retries without a place-back reset. Evaluation returns to VLA "
              "for container placement and must never run this training reset. Use the existing "
              "bounded per-tick control primitives and task-specific fault handling."),
        signature=(
            "class LegoGraspReset:\n"
            "    def __init__(self, seed=None): ...   # attribute place_z plumbed by the agent\n"
            "    def act(self, obs: dict) -> dict     # per-tick action via injected ik-servo primitives\n"
            "    def done(self, obs: dict) -> bool    # open + retracted above the window\n"
            "    def reset(self) -> None\n"
            "    # attribute failed: bool (True -> the agent escalates to Call-Human)\n"),
        api_doc=OBS_AND_PRIMITIVES,
        reference_notes=("Current human training uses place_in_place=True and place_region=None. "
                         "Do not introduce random placement or XY gates from historical specs. "
                         "The command convention is 1.0 fully open; measured reopening and bounded "
                         "lower/release completion remain required by the active configuration."),
    )


def artifact_specs() -> list[ArtifactSpec]:
    return [verifiers_spec(), selector_spec(), reset_spec()]
