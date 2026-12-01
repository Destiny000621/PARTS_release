class EarbudCaseSelector:
    """VLA -> RL entry for the BIMANUAL case-handover sub-task (RL0).

    The sub-task starts BEFORE the right arm grasps the case: pi0.5 drives the
    approach from the home pose; RL takes over on the pre-grasp descent so the
    residual shapes the grasp, the handover, the left hold and the lid flip.

      proprio ENTRY (30 Hz): RIGHT gripper open (>= right_open_min) AND LEFT
      gripper open (>= left_open_min) AND right link_6 inside `zone`
      (x0,x1,y0,y1,z0,z1 in the right base frame; demo grasp x 0.41-0.44,
      y 0.17-0.21, z 0.13 -> the default zone is widened for restage
      variation and tops at z 0.22 = ~9 cm above the table on the descent);
      image VETO (optional, veto_on_case / veto_on_held): a check_initial
      verdict saying case_present=True or held=True blocks — but ONLY if its
      frame was captured AFTER this VLA phase began and it is <= latch_s old.
      Live run 2026-09-05 18:04: the previous episode's end-of-rollout
      verdict (case in the left hand) and a false positive taken at the home
      pose (case on the table under the left wrist cam) vetoed the whole 2 s
      pre-grasp window and pi0.5 grasped the case itself. Both vetoes are
      redundant with the proprio gates (an OPEN left gripper holds no case,
      an OPEN right gripper holds no bud), so the RL0 config turns them off.
      Silence never blocks (proprio entry; the verifier owns every exit).

    No RL->VLA exit here (the verifier owns success / failure / timeout).
    """

    LATCH_S = 30.0
    ZONE = (0.30, 0.55, 0.05, 0.35, 0.00, 0.22)   # x0,x1,y0,y1,z0,z1 (right base frame)

    def __init__(self, side: str = "right", start_frames: int = 3, success_frames: int = 75,
                 lift_m: float = 0.0, center_frac: float = 0.0,
                 approach_z_min: float = None, approach_z_max: float = None,
                 region=None, strict_wrist: bool = False, confirm_veto: bool = False,
                 stand_veto: bool = False, zone=None, latch_s: float = None,
                 right_open_min: float = 0.70, left_open_min: float = 0.85,
                 veto_on_case: bool = True, veto_on_held: bool = True):
        self.side = str(side)
        self.start_frames = max(1, int(start_frames))
        self.success_frames = int(success_frames)      # protocol compat (no rl exit)
        self.lift_m = float(lift_m)                     # protocol compat
        self.center_frac = float(center_frac)           # protocol compat
        self.region = region                            # protocol compat
        self.strict_wrist = bool(strict_wrist)          # protocol compat
        self.confirm_veto = bool(confirm_veto)          # protocol compat
        self.stand_veto = bool(stand_veto)              # protocol compat
        z = list(zone) if zone is not None else list(self.ZONE)
        if approach_z_min is not None:
            z[4] = float(approach_z_min)
        if approach_z_max is not None:
            z[5] = float(approach_z_max)
        self.zone = tuple(float(v) for v in z)
        self.latch_s = float(latch_s) if latch_s is not None else self.LATCH_S
        self.right_open_min = float(right_open_min)
        self.left_open_min = float(left_open_min)
        self.veto_on_case = bool(veto_on_case)
        self.veto_on_held = bool(veto_on_held)
        self._mode = None
        self._above_count = 0
        self._last_block_log = 0.0
        self._phase_t0 = float("-inf")     # monotonic start of the current mode (veto freshness)

    def reset_entry(self):
        """A new staged cycle must rebuild the entry streak and freshness anchor."""
        self._mode = None
        self._above_count = 0
        self._phase_t0 = float("-inf")

    # -- lanes ------------------------------------------------------------
    def _initial(self, obs):
        """check_initial verdict (or None: lane missing/silent/errored). Also
        ISSUES the lane every tick (throttled inside) so a verdict is warm."""
        try:
            _ci = check_initial
        except NameError:
            return None
        if _ci is None:
            return None
        try:
            right = obs[f"{self.side}_wrist_camera"]["images"].get(
                "rgb_hd", obs[f"{self.side}_wrist_camera"]["images"]["rgb"])
            left = obs["left_wrist_camera"]["images"].get(
                "rgb_hd", obs["left_wrist_camera"]["images"]["rgb"])
        except Exception:
            return None
        try:
            return _ci(right, left)
        except Exception:
            return None

    def _veto(self, obs) -> str:
        """'' = no veto; else the reason. Only a verdict whose FRAME was captured
        after this VLA phase began (and <= latch_s old) may veto."""
        r = self._initial(obs)
        if r is None or not (self.veto_on_case or self.veto_on_held):
            return ""
        t_cap = r.get("t_issue")
        if t_cap is None:
            t_cap = r.get("t_mono")
        if t_cap is not None:
            try:
                import time as _t
                if float(t_cap) < self._phase_t0:
                    return ""                              # captured before this approach
                if _t.monotonic() - float(t_cap) > self.latch_s:
                    return ""                              # too old to veto
            except Exception:
                pass
        if self.veto_on_case and r.get("case_present") is True:
            return "case already in the LEFT gripper (case_present)"
        if self.veto_on_held and r.get("held") is True:
            return "right gripper holds an earbud (held) — past the case stage"
        return ""

    # -- protocol ---------------------------------------------------------
    def select(self, obs: dict, mode: str):
        if mode != self._mode:
            self._mode = mode
            self._above_count = 0
            try:
                import time as _t
                self._phase_t0 = _t.monotonic()
            except Exception:
                self._phase_t0 = float("-inf")
        if mode != "vla":
            return None
        self._initial(obs)                     # keep the lane warm for the verifier
        if self._entry_state(obs):
            self._above_count += 1
        else:
            self._above_count = 0
        if self._above_count >= self.start_frames:
            return "rl"
        return None

    def _entry_state(self, obs: dict) -> bool:
        try:
            rw = gripper_width(obs, side=self.side)
            lw = gripper_width(obs, side="left")
        except Exception:
            return False
        if not (np.isfinite(rw) and np.isfinite(lw)):
            return False
        if rw < self.right_open_min or lw < self.left_open_min:
            return False
        try:
            p = ee_xyz(obs, side=self.side)
        except Exception:
            p = None
        if p is None or not np.all(np.isfinite(p)):
            return False
        x0, x1, y0, y1, z0, z1 = self.zone
        if not (x0 <= p[0] <= x1 and y0 <= p[1] <= y1 and z0 <= p[2] <= z1):
            return False
        why = self._veto(obs)
        if why:
            self._log_block(why)
            return False
        return True

    def _log_block(self, reason: str) -> None:
        import time as _t
        now = _t.monotonic()
        if now - self._last_block_log < 3.0:
            return
        self._last_block_log = now
        try:
            from loguru import logger
            logger.info("[selector] case zone reached, entry BLOCKED by {}", reason)
        except Exception:
            pass
