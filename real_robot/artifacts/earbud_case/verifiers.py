class EarbudCaseVerifiers:
    """Reward verifier for the BIMANUAL case-handover sub-task (RL0):
    right grasps the case -> hands it to the left -> left HOLDS it stably ->
    right opens the lid (and is clear of the case).

    SUCCESS (reward 1) = stable left hold plus asynchronous images:
      proprio  : finite gripper states, left width inside the case-hold band
                 [left_hold_min, left_hold_max] with settling hysteresis;
      STABLE   : for `stable_ticks` consecutive ticks the left width stayed in
                 the band within `width_settle_tol` and the left arm's joint
                 speed stayed <= left_vel_max (user 2026-09-05: "the left arm
                 can't hold the case stably" — stability IS the success);
      image    : `success_votes` DISTINCT fresh check_initial verdicts (both
                 wrists) saying case_present=True ("the OPEN case is in the
                 LEFT gripper") from the current continuous left hold. The
                 right hand may already be picking up an earbud; no sustained
                 right-open gate is required. A fresh case_present=False resets
                 the votes; losing the left hold also clears handover evidence.
    FAILURE (reward 0) = the right grasped AND released the case, and
      `fail_after_release_ticks` later the left gripper is still OPEN with
      `fail_votes` distinct verdicts saying case_present=False (the case was
      never handed over / dropped). Everything else runs to the agent's
      rl_timeout (reward 0) or a pedal label.
    percep_down = the initial lane silent for `detect_outage_ticks` (never run
      blind; the agent Call-Humans).
    start_ok (HUMAN -> resume scene-ready) = both grippers open AND (with
      resume_needs_case_gone) the freshest verdict does not show the case in
      the left gripper — the human has taken it out and restaged it.
    Evaluation can opt into bounded post-timeout confirmation. It snapshots
    the terminal wrists and verifies them in the background while VLA resumes.
    """
    RIGHT_OPEN = 0.70
    LEFT_OPEN = 0.85

    def __init__(self, side: str = "right", stable_frames: int = 30, lift_m: float = 0.0,
                 success_image_confirm: bool = True, fallen_terminates: bool = False,
                 success_votes: int = 2, fail_votes: int = 2, stable_ticks: int = 30,
                 left_hold_min: float = 0.04, left_hold_max: float = 0.70,
                 right_release_min: float = 0.50, grasp_width_max: float = 0.45,
                 left_vel_max: float = 0.20, width_settle_tol: float = 0.03,
                 lane_stale_s: float = 20.0, detect_outage_ticks: int = 900,
                 fail_after_release_ticks: int = 300, resume_needs_case_gone: bool = True,
                 confirm_after_timeout: bool = False):
        self.side = str(side)
        self.stable_frames = max(1, int(stable_frames))     # protocol compat (unused)
        self.lift_m = float(lift_m)                         # protocol compat (unused)
        self.success_image_confirm = bool(success_image_confirm)
        self.fallen_terminates = bool(fallen_terminates)    # protocol compat (unused)
        self.success_votes = max(1, int(success_votes))
        self.fail_votes = max(1, int(fail_votes))
        self.stable_ticks = max(1, int(stable_ticks))
        self.left_hold_min = float(left_hold_min)
        self.left_hold_max = float(left_hold_max)
        self.right_release_min = float(right_release_min)
        self.grasp_width_max = float(grasp_width_max)
        self.left_vel_max = float(left_vel_max)
        self.width_settle_tol = float(width_settle_tol)
        self.lane_stale_s = float(lane_stale_s)
        self.detect_outage_ticks = max(1, int(detect_outage_ticks))
        self.fail_after_release_ticks = max(1, int(fail_after_release_ticks))
        self.resume_needs_case_gone = bool(resume_needs_case_gone)
        self.confirm_after_timeout = bool(confirm_after_timeout)
        self.last_grasp_z = None      # protocol compat
        self._epoch = 0
        self._reset()

    # -- lanes ------------------------------------------------------------
    def _cam_rgb(self, obs, cam):
        try:
            images = obs[cam]["images"]
            rgb = images.get("rgb_hd")
            return images.get("rgb") if rgb is None else rgb
        except Exception:
            return None

    def _initial(self, obs):
        """Fresh check_initial verdict (both wrists) or None (silent / stale)."""
        try:
            _ci = check_initial
        except NameError:
            return None
        if _ci is None:
            return None
        right = self._cam_rgb(obs, f"{self.side}_wrist_camera")
        left = self._cam_rgb(obs, "left_wrist_camera")
        if right is None or left is None:
            return None
        try:
            r = _ci(right, left)
        except Exception:
            return None
        if r is None:
            return None
        t = r.get("t_issue", r.get("t_mono"))
        if t is not None:
            try:
                import time as _t
                age = _t.monotonic() - float(t)
                if not np.isfinite(age) or age < 0 or age > self.lane_stale_s:
                    return None
            except Exception:
                return None
        return r

    # -- protocol ---------------------------------------------------------
    def evaluate(self, obs: dict) -> dict:
        result = {"start_ok": False, "success": False, "failure": False,
                  "unrecoverable": False, "percep_down": False, "reason": "",
                  "vial_visible": True, "vial_fallen": False, "vial_standing": True,
                  "released": self._released, "end_pending": self._end_pending}
        try:
            rw = gripper_width(obs, side=self.side)
            lw = gripper_width(obs, side="left")
        except Exception:
            self._clear_hold_evidence()
            return result
        if not (np.isfinite(rw) and np.isfinite(lw)):
            self._clear_hold_evidence()
            return result
        lv = joint_speed(obs, side="left")

        # --- image lane (distinct fresh verdicts only) ---
        r = self._initial(obs)
        if r is None:
            self._case_silent += 1
        else:
            self._case_silent = 0
        case_now = None if r is None else bool(r.get("case_present"))

        # --- right gripper grasp / release edges ---
        if self._prev_rw is not None:
            if (not self._grasped and self._prev_rw >= self.RIGHT_OPEN
                    and rw <= self.grasp_width_max):
                self._grasped = True
            if (self._grasped and not self._released
                    and rw >= self.right_release_min
                    and self._prev_rw < self.right_release_min):
                self._released = True
                self._since_release = 0
        self._prev_rw = rw
        if self._released:
            self._since_release += 1
        result["released"] = self._released

        # --- continuous left hold, with width hysteresis ---
        # A .039 reading must not erase a hold admitted at .040 when the
        # existing settling tolerance is .03. A clearly open/empty gripper
        # still invalidates all evidence. Admission keeps the original band.
        import time as _t
        in_band = self.left_hold_min <= lw <= self.left_hold_max
        continuing = (self._hold_started_at is not None
                      and max(0., self.left_hold_min - self.width_settle_tol) < lw
                      <= self.left_hold_max + self.width_settle_tol)
        if not in_band and not continuing:
            self._clear_hold_evidence()
        elif self._hold_started_at is None:
            self._hold_started_at = _t.monotonic()
        holding = self._hold_started_at is not None
        if holding:
            self._lw_hist.append(lw)
            self._lv_hist.append(lv)
            if len(self._lw_hist) > self.stable_ticks:
                self._lw_hist.pop(0)
                self._lv_hist.pop(0)
        stable = (len(self._lw_hist) >= self.stable_ticks
                  and (max(self._lw_hist) - min(self._lw_hist)) <= self.width_settle_tol
                  and max(self._lv_hist) <= self.left_vel_max)

        # --- votes ---
        now = _t.monotonic()
        self._success_vote_times = [t for t in self._success_vote_times
                                    if 0 <= now - t <= self.lane_stale_s]
        self._timeout_negative_times = [t for t in self._timeout_negative_times
                                        if 0 <= now - t <= self.lane_stale_s]
        self._succ_votes = len(self._success_vote_times)
        if r is not None:
            key = r.get("t_mono")
            key = id(r) if key is None else key
            if key not in self._seen_keys:
                self._seen_keys.add(key)
                # Use the captured/issued frame's hold, not the right-hand
                # pose at HTTP completion. Cached pre-hold frames cannot vote.
                captured = r.get("t_issue", r.get("t_mono"))
                try:
                    from_this_hold = (holding and np.isfinite(float(captured))
                                      and float(captured) >= self._hold_started_at)
                except (TypeError, ValueError, OverflowError):
                    from_this_hold = False
                try:
                    after_timeout = (self._timeout_started_at is not None
                                     and np.isfinite(float(captured))
                                     and float(captured) >= self._timeout_started_at)
                except (TypeError, ValueError, OverflowError):
                    after_timeout = False
                if after_timeout:
                    if case_now:
                        self._timeout_negative_times = []
                    else:
                        self._timeout_negative_times.append(float(captured))
                if case_now:
                    if from_this_hold:
                        self._success_vote_times.append(float(captured))
                        self._succ_votes = len(self._success_vote_times)
                else:
                    if from_this_hold:
                        self._success_vote_times = []
                        self._succ_votes = 0          # lid not open / not seated yet
                    if self._released:
                        self._fail_votes += 1

        # --- decisions ---
        if not self._decided:
            if holding and stable and self._succ_votes >= self.success_votes:
                self._decided = True
                self._decided_success = True
            elif self._end_pending and len(self._timeout_negative_times) >= self.fail_votes:
                self._decided = True
                self._decided_success = False
                self._decided_reason = "open case not confirmed by %d post-timeout image votes" % self.fail_votes
            elif (self._released and self._since_release >= self.fail_after_release_ticks
                  and lw >= self.LEFT_OPEN and self._fail_votes >= self.fail_votes):
                self._decided = True
                self._decided_success = False
                self._decided_reason = ("case not handed over: right released, left gripper "
                                        "open, %d verdicts see no case in the left gripper"
                                        % self._fail_votes)
        if self._decided:
            if self._decided_success:
                result["success"] = True
            else:
                result["failure"] = True
                result["reason"] = self._decided_reason

        # --- scene-ready (HUMAN -> resume) + outage ---
        both_open = rw >= self.RIGHT_OPEN and lw >= self.LEFT_OPEN
        case_gone = (case_now is not True)
        result["start_ok"] = both_open and (case_gone or not self.resume_needs_case_gone)
        result["percep_down"] = self._case_silent >= self.detect_outage_ticks
        if result["percep_down"] and not result["reason"]:
            result["reason"] = "initial (case) lane silent for %d ticks" % self._case_silent
        result["case_gate"] = dict(
            left_width=float(lw), right_width=float(rw),
            left_speed=float(lv) if np.isfinite(lv) else None,
            holding=holding, stable=bool(stable),
            success_votes=self._succ_votes, required_votes=self.success_votes,
            timeout_negative_votes=len(self._timeout_negative_times),
            case_present=case_now)
        return result

    def force_end(self, obs) -> bool:
        if not self.confirm_after_timeout or self._decided:
            return False
        if (self._cam_rgb(obs, f"{self.side}_wrist_camera") is None
                or self._cam_rgb(obs, "left_wrist_camera") is None):
            return False
        if not self._end_pending:
            import time as _t
            self._timeout_started_at = _t.monotonic()
            self._timeout_negative_times = []
            self._end_pending = True
        return True

    def begin_background_verification(self, obs) -> bool:
        """Snapshot the terminal scene once, without replaying proprio ticks.

        Evaluation can return control to VLA while these frozen frames are
        checked. The open case must be visually confirmed in the left hand;
        the old right-open timing latch is not required for this terminal
        image check. Its result belongs only to the attempt being ended.
        """
        if not self.confirm_after_timeout:
            return False
        if self._background_pair is not None:
            return True
        try:
            rw = gripper_width(obs, side=self.side)
            lw = gripper_width(obs, side="left")
            if not (np.isfinite(rw) and np.isfinite(lw)):
                return False
            if not (max(0., self.left_hold_min - self.width_settle_tol) < lw
                    <= self.left_hold_max + self.width_settle_tol):
                return False
            pair = []
            for cam in (f"{self.side}_wrist_camera", "left_wrist_camera"):
                rgb = self._cam_rgb(obs, cam)
                if rgb is None:
                    return False
                rgb = np.array(rgb, copy=True)
                if rgb.ndim != 3 or rgb.shape[-1] != 3 or not all(rgb.shape) \
                        or not np.all(np.isfinite(rgb)):
                    return False
                pair.append(rgb)
        except (KeyError, TypeError, ValueError, IndexError):
            return False
        import time as _t
        from uuid import uuid4
        self._epoch += 1
        # Different stage/verifier instances can share a detector cache.
        # A fresh namespace also retires results from replaced instances.
        self._background_namespace = uuid4().int
        self._background_pair = tuple(pair)
        self._background_started_at = _t.monotonic()
        return True

    def poll_background_verification(self) -> dict:
        """Non-blocking votes on stored images; the chain owns the wall timeout."""
        result = {"success": False, "failure": False,
                  "end_pending": self._background_pair is not None, "reason": ""}
        if self._background_pair is None:
            return result
        if self._background_result is not None:
            return dict(self._background_result)
        import time as _t
        now = _t.monotonic()
        if self._background_sent < 6:
            k = self._background_sent + 1
            due = now - self._background_started_at >= (k - 1) * 1.0
            if due and (k <= self.success_votes or not self._background_open):
                self._background_sent = k
                self._background_open[k] = now
        for k, issued in list(self._background_open.items()):
            key = self._background_namespace * 10 + k
            try:
                reply = check_initial(*self._background_pair, epoch=key)
            except Exception:
                reply = None
            fresh = False
            if isinstance(reply, dict):
                try:
                    stamp = float(reply.get("t_issue", reply.get("t_mono")))
                    fresh = (np.isfinite(stamp) and issued <= stamp <= _t.monotonic()
                             and _t.monotonic() - stamp <= self.lane_stale_s)
                except (TypeError, ValueError, OverflowError):
                    pass
            case = reply.get("case_present") if fresh else None
            if isinstance(case, (bool, np.bool_)):
                self._background_votes[0 if case else 1] += 1
                del self._background_open[k]
            elif now - issued >= self.lane_stale_s:
                del self._background_open[k]
        if self._background_votes[0] >= self.success_votes:
            result.update(success=True, end_pending=False,
                          reason="open case confirmed in terminal wrist images")
        elif self._background_votes[1] >= self.fail_votes:
            result.update(failure=True, end_pending=False,
                          reason="open case not confirmed in terminal wrist images")
        if result["success"] or result["failure"]:
            self._background_result = dict(result)
        return result

    def _clear_hold_evidence(self):
        self._hold_started_at = None
        self._lw_hist = []
        self._lv_hist = []
        self._success_vote_times = []
        self._succ_votes = 0

    def _reset(self):
        self._prev_rw = None
        self._grasped = False
        self._released = False
        self._since_release = 0
        self._clear_hold_evidence()
        self._fail_votes = 0
        self._seen_keys = set()
        self._case_silent = 0
        self._decided = False
        self._decided_success = False
        self._decided_reason = ""
        self._end_pending = False
        self._timeout_started_at = None
        self._timeout_negative_times = []
        self._background_pair = None
        self._background_namespace = None
        self._background_started_at = None
        self._background_sent = 0
        self._background_open = {}
        self._background_votes = [0, 0]
        self._background_result = None
        self._epoch += 1
