# Primitives for the franka_cable_insert artifacts (exec'd — NO imports).
#
# The loader (avantbot franka_artifacts.py, or an offline bench) execs this file
# with a namespace containing: np, ee_pos(obs), gripper_width(obs), wrist_rgb(obs),
# sam3(rgb, prompt, lane), vlm_json(frames, prompt, lane, epoch), bands (the mined
# selector_bands.json dict). primitives_dict() returns the names injected into
# selector.py / verifiers.py.
#
# Units (data_log_eval_wcrop conventions, mined 2026-09-03 from 17 SFT rollouts):
#   gripper_width: 1.0 = open, ~0.09-0.13 = closed on the cable
#   ee_pos: metres, robot base frame; the left-router port cluster sits at
#   ~[0.494, -0.016, 0.339]; entry states span z 0.33-0.46.

# PAIR-DIFF verdict (YAM insert-era pattern): a single frame cannot distinguish
# "a cable is seated" from "THIS attempt seated a cable" — the same episode's
# previously-inserted cable stays in view and single-frame prompts false-success
# on it (benched 2026-09-03 on the SFT eval corpus). So the verifier compares the
# attempt's ENTRY frame with the post-release frame and asks for a NEW seat.
SEATED_PROMPT = (
    "You see TWO wrist-camera photos of a robot workspace with a black router that "
    "has orange ethernet (RJ45) ports: image 1 is BEFORE an insertion attempt, "
    "image 2 is AFTER it. Decide whether a NEW cable plug became FULLY SEATED in "
    "one of the router's ports between the two images: in image 2 the plug body "
    "must be inside a port, flush with the housing, with its cable hanging from "
    "the port — in a port that did NOT already hold a seated plug in image 1. A "
    "plug resting against the housing, dangling below a port, held by the gripper, "
    "or lying loose is NOT seated. A plug that was already seated in image 1 does "
    'NOT count. Reply with ONLY this JSON: {"result": "success"} if a new plug is '
    'fully seated, {"result": "not_done"} if not, {"result": "cannot_tell"} if '
    "the views are occluded or ambiguous."
)

ROUTER_PROMPT = "black router with orange ethernet ports"

# VLA -> RL entry confirm (user rule 2026-09-03): RL takes over the moment the
# gripper has UNPLUGGED the cable from the right router. The width band says
# "held"; this prompt makes the call SAM3 cannot (a segmentation model can't
# judge in-port vs out-of-port): is the held plug OUT of the port?
UNPLUG_PROMPT = (
    "You see a wrist-camera photo of a robot gripper interacting with a router that "
    "has ethernet (RJ45) ports. The gripper is holding a cable plug. Decide whether "
    "the held plug is FULLY OUT of the router's port (unplugged, hanging free in the "
    "gripper, clear of the port) or STILL INSERTED in a port (the plug body still "
    "sits inside the port even though the gripper grips it). Reply with ONLY this "
    'JSON: {"result": "unplugged"} if the held plug is fully out of the port, '
    '{"result": "still_plugged"} if it is still inserted, {"result": "cannot_tell"} '
    "if the view is occluded or ambiguous."
)

# Timeout verdict (2026-09-03 session 4): the policy can seat the plug and KEEP
# GRIPPING it until the RL budget expires — no release edge, so the normal ladder
# never arms and a genuine success scored 0. At force_end the verifier judges the
# final state with this held-tolerant pair-diff instead.
SEATED_HELD_PROMPT = (
    "You see TWO wrist-camera photos of a robot workspace with a black router that "
    "has orange ethernet (RJ45) ports: image 1 is BEFORE an insertion attempt, "
    "image 2 is the current state. Decide whether a NEW cable plug became FULLY "
    "INSERTED into one of the router's ports between the two images. The plug MAY "
    "still be held by the gripper — that is fine. THE DECISIVE CHECK: in image 2, "
    "is any part of the rigid plug body (the blue/metal connector, ~2 cm long) "
    "still visible OUTSIDE the port face, between the gripper fingers and the "
    "router housing? If yes — the plug is merely aligned, touching, or partially "
    "inserted — answer not_done, even if the tip appears to enter the opening. "
    "Fully inserted means the plug body has disappeared into the port so that only "
    "the cable (and possibly its soft boot) emerges from the port face. Reply with "
    'ONLY this JSON: {"result": "success"} if a new plug is fully inserted, '
    '{"result": "not_done"} if not, {"result": "cannot_tell"} if the view is '
    "occluded or ambiguous."
)

# LEAN seat prompt (benched 2026-09-04 vs claude-fable-5-1: 5/6 vs the full
# prompt's 4/6, and the only model+prompt combo that consistently rejected BOTH
# aligned-at-mouth FP frames; gemini behaves identically on lean vs full — the
# model, not the prompt, was gemini's limiter). Used by seated_held_vote.
SEATED_HELD_LEAN_PROMPT = (
    "Two robot wrist-camera photos: image 1 = before an insertion attempt, "
    "image 2 = now. Did a NEW cable plug become FULLY inserted into a router "
    "port between them (plug body swallowed, only cable emerging)? The gripper "
    "may still hold it. A plug aligned at or touching the port mouth with its "
    "body visible outside is NOT inserted. "
    'Reply ONLY {"result": "success"} or {"result": "not_done"} or '
    '{"result": "cannot_tell"}.'
)

# CONFIRMATION vote (decorrelated phrasing — session 6: a shallow viewing angle
# made an ALIGNED plug look inserted, and the frozen confirm judged the same
# illusion. The confirm asks a different question about the plug/port boundary so
# a viewpoint artifact must fool two distinct judgments.)
SEATED_CONFIRM_PROMPT = (
    "You see TWO wrist-camera photos of a router with orange ethernet ports "
    "(image 1 = before, image 2 = now). Look ONLY at the boundary between the "
    "held cable plug and the port in image 2 and estimate how much of the rigid "
    "plug body (the ~2 cm blue/metal connector) remains OUTSIDE the port face. "
    'Reply with ONLY this JSON: {"result": "success"} if essentially none of the '
    "plug body is outside (it is swallowed by the port, only cable emerging), "
    '{"result": "not_done"} if a visible length of plug body is still outside '
    '(aligned/touching/partially in), {"result": "cannot_tell"} if you cannot '
    "see the boundary."
)

# HOME-VIEW CORROBORATION (user decision 2026-09-04, FP class #3): three
# aligned-at-mouth false positives beat the stroke gate + hardened prompt +
# decorrelated freeze-confirm, and the wrench does NOT discriminate (the FP had
# the STRONGEST |F|, 18.8 N — jamming at the mouth out-pulls a clean snap-in).
# The physical disambiguator is the reset itself: the agent already opens the
# gripper and homes after every episode; a truly seated plug survives that, an
# aligned one drops. So a seat verdict is PROVISIONAL until one vote from the
# settled home view confirms a plug seated in the LEFT router.
SEATED_HOME_PROMPT = (
    "You see TWO wrist-camera photos from a robot cable-insertion attempt: image 1 "
    "is the START of the attempt (the gripper holding a just-unplugged cable near "
    "a router), image 2 is AFTER the attempt, taken from the robot's HOME position "
    "with the gripper open and away from the routers. Decide whether the attempt "
    "left a cable plug FULLY SEATED in a port of the LEFT-side router in image 2 "
    "(the router on the left side of the image). Fully seated: the plug body is "
    "inside a port, flush with the housing, only the cable emerging, nothing "
    "holding it. If the left router's ports are all empty, or a plug is dangling "
    "below a port, resting against the housing, or lying loose, the attempt "
    'failed. Reply with ONLY this JSON: {"result": "success"} if a plug is fully '
    'seated in the left router, {"result": "not_done"} if not, '
    '{"result": "cannot_tell"} if the left router is not visible or the view is '
    "ambiguous."
)

# RESET -> VLA gate (user rule 2026-09-03): after the auto re-home the arm stays
# FROZEN until the wrist camera confirms the whole-task start state — a cable
# plugged back into the RIGHT router (the right-hand router in the home view).
START_PROMPT = (
    "You see a wrist-camera photo of a robot workspace with routers that have "
    "ethernet (RJ45) ports. Decide whether a cable plug is currently SEATED in a "
    "port of the router on the RIGHT side of the image (the task's start state: "
    "the cable plugged into the right router, no cable held by the gripper). "
    'Reply with ONLY this JSON: {"result": "ready"} if a plug is seated in the '
    'right router and the gripper is empty, {"result": "not_ready"} otherwise, '
    '{"result": "cannot_tell"} if the view is occluded or ambiguous.'
)


def primitives_dict(  # noqa: ANN001
    np, ee_pos, gripper_width, wrist_rgb, sam3, vlm_json, bands, wrist_rgb_full=None
):
    zone_lo = np.asarray(bands.get("zone_lo", [0.43, -0.08, 0.29]), float)
    zone_hi = np.asarray(bands.get("zone_hi", [0.56, 0.05, 0.46]), float)
    width_band = tuple(bands.get("entry_width_band", [0.10, 0.45]))

    def in_zone(obs):  # noqa: ANN001, ANN202
        p = ee_pos(obs)
        return bool((p >= zone_lo).all() and (p <= zone_hi).all())

    def cable_held(obs):  # noqa: ANN001, ANN202
        try:  # a transiently missing gripper reading is "not held", never a crash
            w = gripper_width(obs)
        except Exception:
            return False
        return bool(width_band[0] <= w <= width_band[1])

    def gripper_open(obs):  # noqa: ANN001, ANN202
        try:
            return bool(gripper_width(obs) > 0.85)
        except Exception:
            return False

    def router_visible(obs, lane="selector"):  # noqa: ANN001, ANN202
        """SAM3 wrist confirm: None = no verdict yet (lane silent), else bool."""
        rgb = wrist_rgb(obs)
        if rgb is None:
            return None
        v = sam3(rgb, ROUTER_PROMPT, lane=lane)
        if v is None:
            return None
        hits = [r for r in v["results"] if r["score"] >= 0.30 and r["area_frac"] >= 0.01]
        return bool(hits)

    def seated_vote(before, after, epoch):  # noqa: ANN001, ANN202
        """One VLM pair-diff seat verdict (entry frame vs post-release frame)."""
        return vlm_json([before, after], SEATED_PROMPT, lane="seated", epoch=epoch)

    def seated_held_vote(before, after, epoch):  # noqa: ANN001, ANN202
        """Primary seat vote: fully-inserted counts even with the gripper attached."""
        return vlm_json([before, after], SEATED_HELD_LEAN_PROMPT, lane="seated_held", epoch=epoch)

    def seated_confirm_vote(before, after, epoch):  # noqa: ANN001, ANN202
        """Decorrelated confirmation vote (plug/port boundary phrasing)."""
        return vlm_json([before, after], SEATED_CONFIRM_PROMPT, lane="seated_conf", epoch=epoch)

    def seated_home_vote(before, after, epoch):  # noqa: ANN001, ANN202
        """Post-reset corroboration: entry frame vs the settled HOME view."""
        return vlm_json([before, after], SEATED_HOME_PROMPT, lane="seated_home", epoch=epoch)

    def unplug_vote(obs, epoch):  # noqa: ANN001, ANN202
        """VLA->RL entry confirm on the live wrist frame; None until the lane answers."""
        rgb = wrist_rgb(obs)
        if rgb is None:
            return None
        return vlm_json([rgb], UNPLUG_PROMPT, lane="unplug", epoch=epoch)

    def start_vote(obs, epoch):  # noqa: ANN001, ANN202
        """RESET->VLA start-state confirm on the live wrist frame."""
        rgb = wrist_rgb(obs)
        if rgb is None:
            return None
        return vlm_json([rgb], START_PROMPT, lane="start", epoch=epoch)

    port_center = np.asarray(bands.get("port_center", [0.494, -0.016, 0.339]), float)
    # Insert-stroke gate (user rule 2026-09-04): the insert is a DOWNWARD stroke
    # (demos: hover z 0.40-0.46, seat z 0.31-0.36). No seat vote until the EE has
    # descended into the insertion band — an aligned hover can never be judged.
    insert_z_max = float(port_center[2]) + 0.025

    def insert_stroke(obs):  # noqa: ANN001, ANN202
        """True when the EE is low enough that an insert is actually being tried."""
        try:
            return bool(ee_pos(obs)[2] <= insert_z_max)
        except Exception:
            return False

    return {
        "in_zone": in_zone,
        "insert_stroke": insert_stroke,
        "PORT_CENTER": port_center,
        "INSERT_Z_MAX": insert_z_max,
        "cable_held": cable_held,
        "gripper_open": gripper_open,
        "router_visible": router_visible,
        "seated_vote": seated_vote,
        "seated_held_vote": seated_held_vote,
        "seated_confirm_vote": seated_confirm_vote,
        "seated_home_vote": seated_home_vote,
        "unplug_vote": unplug_vote,
        "start_vote": start_vote,
        "gripper_width": gripper_width,
        "ee_pos": ee_pos,
        "wrist_rgb": wrist_rgb,
        # UNCROPPED wrist view (user rule 2026-09-04: the verifier MAY use the
        # full frame; the RL policy stays on the wcrop). The wcrop box excludes
        # the LEFT router from the home view, so the home-view corroboration is
        # the lane that needs it. None when the loader predates the accessor.
        "wrist_rgb_full": wrist_rgb_full,
        "ZONE_LO": zone_lo,
        "ZONE_HI": zone_hi,
        "WIDTH_BAND": width_band,
        "SEATED_PROMPT": SEATED_PROMPT,
        "ROUTER_PROMPT": ROUTER_PROMPT,
        "UNPLUG_PROMPT": UNPLUG_PROMPT,
        "START_PROMPT": START_PROMPT,
    }
