class EarbudInsertVerifiers:
    """Reward verifier for the right-arm EARBUD-INSERT sub-task (YAM-abc).

    PERCEPTION = per-lane VLM bench winners (user decisions 2026-08-14: SAM3
    replaced — a segmenter cannot answer this task's semantic questions; BOTH
    wrist cameras decide rollout success):

    - check_initial (both wrists, ONE call, gemini-3.5-flash prompt v3+above):
      serves the CASE WATCH (case_present) and lane LIVENESS here, on the
      UN-EPOCHED lane shared with the selector — one flash stream for the
      whole loop (review 2026-08-14 [10]: the epoched copy doubled QPS and
      was cold at every RL entry [1][5]; nothing attempt-scoped is consumed
      from it, so no epoch is needed — the alignment check below keeps its
      epoch+attempt keys where leakage actually matters).
    - check_inserted = DUAL-WRIST ALIGNMENT (gemini-robotics-er, bench 31/32
      vs 27-28 single-view; flash dual missed 8/11 seats): both synchronized
      post-settle frames [RIGHT after, LEFT after]. Success rule (user): the
      bud sits FLUSH in the hole, lid closable — draped/misaligned = failure.

    CONFIRM LADDER: PIPELINED attempts with ASYMMETRIC voting (user
    2026-08-14: "the success verify process should not cost a lot of time" —
    attempts run CONCURRENTLY on the detector's worker pool instead of
    serially). The first success_votes attempts are issued attempt_gap_ticks
    apart (fresh, decorrelated frames — the arm drifts) WITHOUT waiting for
    each other's verdicts; further attempts are issued only if votes split
    or time out. Each attempt keeps its cache key (epoch*100+k) until ITS
    verdict is read or attempt_timeout_ticks passes (review [0][8]: never
    rotate a key past an in-flight verdict). Thresholds are ASYMMETRIC (r4
    flip-rate measurement: gemini temp-0 coin-flips borderline scenes):
    SUCCESS = success_votes (3) 'success' votes on different frames — no
    single or double flip can mint a reward; FAILURE = majority_votes (2)
    'not_done' votes. Genuine seats measured p~1.0 post-settle, so success
    typically lands ~settle + 2*gap + one call (~11-13 s post-release);
    failure ~9-10 s. Thresholds unreached / all-timeouts -> no decision
    (the rollout ends via the agent's rl timeout — fail-closed, never a
    guess).

    CASE LOST (review [2][7]: a single false verdict used to persist past the
    tick threshold): needs >= case_lost_verdicts DISTINCT case_present=false
    verdicts (t_mono-distinguished) AND case_lost_frames consecutive false
    ticks. LANE LIVENESS resets on ANY verdict in ANY phase (review [6]: the
    old held-phase-only reset latched percep_down forever and wedged HUMAN
    even after the VLM recovered).

    Verdict keys follow the agent protocol: vial_visible = case visible,
    vial_standing True, vial_fallen False, failure = the insert-style early
    end, percep_down = VLM outage (indefinite Call-Human hold; images are
    mandatory — user rule, no proprio fallback).
    """

    OPEN_WIDTH = 0.85

    def __init__(self, side: str = "right", stable_frames: int = 30, lift_m: float = 0.0,
                 success_image_confirm: bool = True, fallen_terminates: bool = False,
                 settle_ticks: int = 90, confirm_every: int = 60, confirm_retries: int = 6,
                 attempt_timeout_ticks: int = 200, attempt_gap_ticks: int = 60,
                 majority_votes: int = 2, success_votes: int = 3,
                 case_lost_frames: int = 90, case_lost_verdicts: int = 2,
                 held_wait_ticks: int = 450,
                 detect_outage_ticks: int = 450, lane_stale_s: float = 20.0,
                 end_after_release: bool = False, end_release_ticks: int = 60,
                 retreat_dq_rad: float = 0.25, retreat_sam3_extra_ticks: int = 30,
                 frame_buffer_every: int = 15, release_width: float = 0.40,
                 zone=(0.13, 0.31, 0.13, 0.26, 0.26, 0.46),
                 confirm_after_timeout: bool = False):
        self.side = str(side)
        self.stable_frames = max(1, int(stable_frames))     # protocol compat (unused)
        self.lift_m = float(lift_m)                         # protocol compat (unused)
        self.success_image_confirm = bool(success_image_confirm)
        self.fallen_terminates = bool(fallen_terminates)    # protocol compat (unused)
        self.settle_ticks = max(1, int(settle_ticks))       # gripper clears + verdict reliable
        self.confirm_every = max(1, int(confirm_every))     # compat (unused: verdict-driven)
        self.confirm_retries = max(1, int(confirm_retries))
        # per-attempt verdict wait: >= align p95 (~4.9 s ER-dual) + queue slack
        self.attempt_timeout_ticks = max(1, int(attempt_timeout_ticks))
        self.attempt_gap_ticks = max(0, int(attempt_gap_ticks))
        # ASYMMETRIC thresholds (2026-08-14 evening, r4 flip-rate measurement:
        # gemini temp-0 coin-flips borderline scenes — repeat-sampling showed
        # a 25-40% per-frame seated rate on a user-verified failure under
        # v10/v11): REWARD needs success_votes (3) independent seated votes;
        # early FAILURE needs majority_votes (2). Genuine seats measured at
        # p~1.0 post-settle, so the extra success vote costs ~2 s; a p=0.1
        # borderline failure scene minting 3 votes before 2 not-seated is <1%.
        self.majority_votes = max(1, int(majority_votes))
        self.success_votes = max(self.majority_votes, int(success_votes))
        self.case_lost_frames = max(1, int(case_lost_frames))
        self.case_lost_verdicts = max(1, int(case_lost_verdicts))
        self.held_wait_ticks = max(1, int(held_wait_ticks))
        self.detect_outage_ticks = max(1, int(detect_outage_ticks))
        # cache-forever lanes: a verdict older than this is an OUTAGE symptom
        # (the t_mono idiom from the lego outage watch, 2026-08-11)
        self.lane_stale_s = float(lane_stale_s)
        # FAST END (user 2026-08-15): "after the gripper releases the earbud
        # ... and moves away from the case (SAM3 and gripper state can tell
        # it), end this rollout in 2 seconds, even if the VLM doesn't give a
        # reward label" — the verdict then comes LATE, from the buffered
        # end-of-rollout frame pairs (result key `end_pending`; the agent
        # holds the terminal transition until success/failure lands).
        # v2 TIMING (live run 22:44 2026-08-15: sustained-retreat counting
        # stretched release->end to 3.3 s while the VLA closed the case):
        # the end_release_ticks countdown runs FROM THE RELEASE EDGE; the
        # retreat is a ONE-TIME corroboration — right-arm JOINT displacement
        # |dq|_L2 momentarily >= retreat_dq_rad (0.25) from the release-tick
        # joints with the gripper open (joint space per user: the VLA's
        # native input/output). Measured: genuine retreats cross 0.25 within
        # 0.4-2 s of release and climb toward ~1 rad; ep0001's recoverable
        # adjustment hover peaked at 0.16-0.18 rad — below threshold, so the
        # countdown can NEVER complete during an adjustment, and a re-grasp
        # (width back in the held band) un-latches the release outright. SAM3 (heldfast lane) must confirm the hand
        # empty; if that lane stays silent, retreat_sam3_extra_ticks later
        # the end fires on gripper+joints alone (never wedge on a lane).
        self._end_after_release = bool(end_after_release)
        # Evaluation may stop motion at the time budget before a usable
        # release-width edge was observed. Opt in to judging that final
        # scene with the same visual vote ladder; a timeout is no verdict.
        self.confirm_after_timeout = bool(confirm_after_timeout)
        self.end_release_ticks = max(1, int(end_release_ticks))
        self.retreat_dq_rad = float(retreat_dq_rad)
        self.retreat_sam3_extra_ticks = max(0, int(retreat_sam3_extra_ticks))
        self.frame_buffer_every = max(1, int(frame_buffer_every))
        # RELEASE width threshold 0.40, not 0.50 (live run 23:03 2026-08-15:
        # the VLA released with a PARTIAL open that plateaued at 0.46-0.48
        # for 11 s — under the old hardcoded 0.50 the release edge never
        # fired, so no fast end, no freeze, no buffer: the case-closing ran
        # as "RL" to the timeout. Held band tops at 0.30 and a case-grip
        # parks ~0.26; every observed release plateaus >= 0.46 — 0.40 splits
        # the gap).
        self.release_width = float(release_width)
        # zone: accepted for config compat, UNUSED since the no-ground-range
        # rule (user 2026-08-14) — entry geometry is image-decided.
        self.zone = tuple(zone)

        self.last_grasp_z = None      # protocol compat (no reset plumbs it)
        self._epoch = 0
        self._reset()

    # -- lanes ---------------------------------------------------------------
    def _cam_rgb(self, obs, cam):
        try:
            images = obs[cam]["images"]
            rgb = images.get("rgb_hd")
            return images.get("rgb") if rgb is None else rgb
        except Exception:
            return None

    def _left_rgb(self, obs):
        return self._cam_rgb(obs, "left_wrist_camera")

    def _initial(self, obs):
        """The UN-EPOCHED check_initial verdict (shared with the selector) or
        None while the lane is silent — including a verdict whose t_mono went
        stale (LiteLLM outage: the cache would otherwise serve it forever)."""
        try:
            _ci = check_initial
        except NameError:
            return None
        if _ci is None:
            return None
        right = self._cam_rgb(obs, f"{self.side}_wrist_camera")
        left = self._left_rgb(obs)
        if right is None or left is None:
            return None
        try:
            r = _ci(right, left)
        except Exception:
            return None
        if r is None:
            return None
        t = r.get("t_mono")
        if t is not None:
            try:
                import time as _t
                if _t.monotonic() - float(t) > self.lane_stale_s:
                    return None                    # stale verdict = outage symptom
            except Exception:
                pass
        return r

    def _pair_check(self, obs, attempt: int):
        """DUAL-WRIST alignment verdict for ladder attempt `attempt`: both
        post-settle frames [RIGHT after, LEFT after] under the attempt's own
        epoch+round+attempt cache key (the key holds until the verdict is
        read or the attempt times out — verdicts are never rotated away
        unread; the first poll of an attempt enqueues ITS frames, later polls
        only read the cache while the call is in flight). In fast-end mode
        the frames come from the BUFFER captured during the retreat window
        (user 2026-08-15: the label comes from the LAST frames of the
        rollout — live frames during the HUMAN reset show human hands);
        attempt k pins buffer entry (k-1) % len so re-polls stay coherent."""
        try:
            _ci = check_inserted
        except NameError:
            return None
        if _ci is None:
            return None
        if self._end_after_release and self._frame_buf:
            right, left = self._frame_buf[(int(attempt) - 1) % len(self._frame_buf)]
        else:
            right = self._cam_rgb(obs, f"{self.side}_wrist_camera")
            left = self._left_rgb(obs)
            if right is None or left is None:
                return None
        # round-namespaced key: a re-grasp discards the old round's votes, so
        # its cached verdicts must never be re-read by the new round's polls
        key = (self._epoch * 10 + self._release_round) * 100 + int(attempt)
        try:
            return _ci(right, left, cam="left_wrist_camera", epoch=key)
        except Exception:
            return None

    def _heldfast(self, obs):
        """Fresh heldfast-lane verdict (SAM3 fin-zone rule) on the RIGHT wrist,
        or None while the lane is silent. Freshness = t_mono at/after the
        release edge (the entry's held=True verdict must never pass as a
        post-release hand check)."""
        try:
            _hf = check_held_fast
        except NameError:
            return None
        if _hf is None:
            return None
        rgb = self._cam_rgb(obs, f"{self.side}_wrist_camera")
        if rgb is None:
            return None
        try:
            r = _hf(rgb)
        except Exception:
            return None
        if r is None:
            return None
        t = r.get("t_mono")
        if t is not None and self._release_t is not None:
            try:
                if float(t) < self._release_t:
                    return None                    # pre-release verdict: stale
            except Exception:
                pass
        return r

    def _right_joints(self, obs):
        try:
            q = np.asarray(obs[self.side]["joint_pos"], dtype=float).reshape(-1)[:6]
            return q if q.size == 6 and np.all(np.isfinite(q)) else None
        except Exception:
            return None

    def _buf_push(self, obs):
        """Copy the current dual-wrist pair into the end-of-rollout buffer."""
        right = self._cam_rgb(obs, f"{self.side}_wrist_camera")
        left = self._left_rgb(obs)
        if right is None or left is None:
            return
        self._frame_buf.append((np.array(right, copy=True), np.array(left, copy=True)))
        if len(self._frame_buf) > 8:
            self._frame_buf.pop(0)

    # -- protocol -------------------------------------------------------------
    def evaluate(self, obs: dict) -> dict:
        # STATE-CARRYING keys are seeded from state, not literals (review
        # 2026-08-15): the transient-bad-obs early returns below hand this
        # dict to the agent as-is — a single NaN-width tick reporting
        # released=False mid-freeze read as a "re-grasp", spuriously
        # un-froze, and re-targeted the terminal reward onto a junk chunk.
        result = {"start_ok": False, "success": False, "failure": False,
                  "unrecoverable": False, "percep_down": False, "reason": "",
                  "vial_visible": True, "vial_fallen": False, "vial_standing": True,
                  "released": self._released, "end_pending": self._end_signaled}

        try:
            width = gripper_width(obs, side=self.side)
        except Exception:
            return result                     # transient bad obs: skip, keep state
        if not np.isfinite(width):
            return result

        holding_band = 0.08 <= width <= 0.30

        # start_ok = scene handed back for the VLA approach (user loop, final
        # 2026-08-14: HUMAN reset -> VLA re-grasps the bud itself -> selector
        # fires the entry at the hover): the gripper is OPEN again. The
        # image gates live in the SELECTOR's entry, which every episode
        # passes through.
        result["start_ok"] = width >= self.OPEN_WIDTH
        # released flag for the agent (user 2026-08-15: post-release behavior
        # during the verify wait must NOT enter the PARTS rollout data — the
        # sub-task ends at the release).
        result["released"] = self._released

        # ONE shared lane read per tick: case watch + liveness. A verdict in
        # ANY phase clears the outage wait (review [6] — the latch must lift
        # when the VLM recovers, or HUMAN can never resume).
        r_init = self._initial(obs)
        if r_init is not None:
            self._held_wait = 0
            self._case_silent = 0
            case = bool(r_init.get("case_present"))
            t = r_init.get("t_mono")
            is_new = t is None or t != self._case_seen_tmono
            if is_new:
                self._case_seen_tmono = t
                if not case:
                    self._case_false_verdicts += 1
                else:
                    self._case_false_verdicts = 0
            if case:
                self._case_false_ticks = 0
            else:
                self._case_false_ticks += 1
            result["vial_visible"] = case
        else:
            self._case_silent += 1
            if holding_band and not self._released:
                self._held_wait += 1
        case_lost = (self._case_false_verdicts >= self.case_lost_verdicts
                     and self._case_false_ticks >= self.case_lost_frames)
        percep_down = self._case_silent >= self.detect_outage_ticks

        if holding_band and not self._released:
            self._held_seen = True

        # RE-GRASP UN-LATCH (user evidence 2026-08-15, session 21:02 ep0001:
        # the gripper released, then re-closed to width 0.10-0.15 to ADJUST
        # the bud — "ep0001 has the potential to be success if the gripper
        # attempt to adjust earbud's pose"): width back in the held band
        # before the end fires -> the rollout CONTINUES. Release, retreat and
        # every pending ladder vote are discarded (frames of a scene being
        # changed must never decide the episode — that early failure verdict
        # is exactly what cut ep0001 off); the round bump retires the old
        # cache keys.
        if self._end_after_release and self._released and holding_band \
                and not self._end_signaled:
            self._release_round = min(self._release_round + 1, 9)
            self._released = False
            self._held_seen = True
            self._since_release = 0
            self._post_release_ticks = 0
            self._retreat_seen = False
            self._joints_seen = False
            self._hand_empty = False
            self._release_q = None
            self._frame_buf = []
            self._attempts_open = {}
            self._succ_votes = 0
            self._fail_votes = 0
            self._confirm_sent = 0

        # RELEASE EDGE: width crosses UP through release_width after a held phase.
        if (not self._released and self._held_seen and width >= self.release_width
                and self._prev_width is not None
                and self._prev_width < self.release_width):
            self._released = True
            self._since_release = 0
            self._post_release_ticks = 0
            self._retreat_seen = False
            self._joints_seen = False
            self._hand_empty = False
            self._release_q = self._right_joints(obs)
            try:
                import time as _t
                self._release_t = _t.monotonic()
            except Exception:
                self._release_t = None
        self._prev_width = width

        # FAST END v2 (live run 22:44 2026-08-15: the countdown used to START
        # only once |dq| crossed threshold AND count only sustained-away
        # ticks — the release->end latency stretched to 3.3 s while the VLA
        # went on CLOSING THE CASE, which the user called out as off-task).
        # The 2 s countdown now runs FROM THE RELEASE EDGE; retreat is a
        # ONE-TIME corroboration (|dq| momentarily >= retreat_dq_rad with the
        # gripper open) rather than the stopwatch. The ep0001 adjustment
        # protection is preserved exactly: an adjustment hover never crosses
        # the dq threshold, so the countdown cannot complete during it, and a
        # held-band re-entry still un-latches the release outright. A LATE
        # retreat (hover, then pull away after the countdown already ran out)
        # ends the rollout the moment the corroboration lands.
        if (self._end_after_release and self._released
                and not self._end_signaled and not self._decided):
            self._post_release_ticks += 1
            q = self._right_joints(obs)
            if q is not None:
                self._joints_seen = True
            dq = (None if q is None or self._release_q is None
                  else float(np.linalg.norm(q - self._release_q)))
            open_now = width >= self.release_width
            if open_now and dq is not None and dq >= self.retreat_dq_rad:
                self._retreat_seen = True
            if open_now:
                if self._post_release_ticks % self.frame_buffer_every == 1 \
                        or self.frame_buffer_every <= 1:
                    self._buf_push(obs)
                hv = self._heldfast(obs)
                if hv is not None:
                    self._hand_empty = not bool(hv.get("held"))
            # joints never readable post-release -> don't wedge on the
            # corroboration (width + SAM3 + countdown still gate the end)
            retreat_ok = self._retreat_seen or not self._joints_seen
            if (self._post_release_ticks >= self.end_release_ticks and retreat_ok
                    and (self._hand_empty
                         or self._post_release_ticks >= self.end_release_ticks
                         + self.retreat_sam3_extra_ticks)):
                self._end_signaled = True
                self._since_end = 0
                self._buf_push(obs)              # the final end-of-rollout pair
        result["end_pending"] = self._end_signaled

        # CONFIRM LADDER (pipelined, MAJORITY): the first majority_votes
        # attempts are ISSUED attempt_gap_ticks apart without waiting for
        # each other; every open attempt is polled each tick and votes once
        # (verdict) or expires (timeout, no vote). Extra attempts spawn only
        # while votes are short of a possible majority. First to
        # majority_votes wins; no majority -> undecided (rl timeout).
        ladder_live = (self._end_signaled if self._end_after_release
                       else self._released)
        if ladder_live and not self._decided:
            self._since_release += 1
            self._since_end += 1
            # ISSUE schedule: the first success_votes attempts open at
            # settle + (k-1)*gap regardless of each other (pipelined);
            # attempts beyond that batch open only once every earlier
            # attempt has resolved (voted or expired) and neither side has
            # reached its threshold yet. Fast-end mode skips the settle wait
            # entirely — the rollout is already over, the buffered frames are
            # already post-retreat — attempts issue gap-spaced from the end.
            want_more = (self._succ_votes < self.success_votes
                         and self._fail_votes < self.majority_votes)
            if want_more and self._confirm_sent < self.confirm_retries:
                k = self._confirm_sent + 1
                due = (self._since_end > (k - 1) * self.attempt_gap_ticks
                       if self._end_after_release
                       else self._since_release >= (self.settle_ticks
                                                    + (k - 1) * self.attempt_gap_ticks))
                beyond_batch = k > self.success_votes
                if due and (not beyond_batch or not self._attempts_open):
                    self._confirm_sent = k
                    self._attempts_open[k] = 0          # attempt -> age
            # POLL every open attempt; vote once per attempt.
            for k in list(self._attempts_open):
                self._attempts_open[k] += 1
                r = self._pair_check(obs, k)
                verdict = str(r.get("result", "")) if r is not None else None
                if verdict == "success":
                    self._succ_votes += 1
                    del self._attempts_open[k]
                elif verdict in ("not_done", "failed", "cannot_tell"):
                    self._fail_votes += 1
                    del self._attempts_open[k]
                elif self._attempts_open[k] >= self.attempt_timeout_ticks:
                    del self._attempts_open[k]          # expired: no vote
            if self._succ_votes >= self.success_votes:
                self._decided = True
                self._decided_success = True
            elif self._fail_votes >= self.majority_votes:
                self._decided = True
                self._decided_success = False
                self._decided_reason = (f"insert not confirmed (alignment: "
                                        f"{self._fail_votes} not-seated votes)")
            elif (self._confirm_sent >= self.confirm_retries
                  and not self._attempts_open):
                # LADDER EXHAUSTED without a threshold (dry-run 20:35: wedged
                # proxy calls expired every attempt; in VLA mode nothing else
                # ends the episode — the loop sat undecided for 20+ s).
                # FAIL-CLOSED: end the episode with reward 0, never a guess.
                self._decided = True
                self._decided_success = False
                self._decided_reason = ("alignment ladder exhausted without a verdict "
                                        "majority (VLM slow/unavailable?) — reward 0")

        # STICKY verdict (review 2026-08-15: a one-tick verdict landing while
        # the loop is PAUSED — pedal pressed mid-retreat — had NO consumer and
        # was lost forever; the fast-ended episode then fail-closed a genuine
        # success to reward 0). Re-emit every tick until whoever consumes it
        # resets the verifier (every consumer path does).
        if self._decided:
            if self._decided_success:
                result["success"] = True
            else:
                result["failure"] = True
                if not result["reason"]:
                    result["reason"] = self._decided_reason

        # OUTAGE escalation (user rule: images mandatory; VLM down -> human):
        # the shared lane silent through a held phase, or dead overall.
        held_lane_down = self._held_wait >= self.held_wait_ticks
        if held_lane_down or percep_down:
            result["percep_down"] = True
            result["unrecoverable"] = True
            result["reason"] = ("VLM lane unavailable (LiteLLM proxy) — image "
                               "confirmation is mandatory; check the proxy and "
                               "the network")
        elif case_lost:
            result["unrecoverable"] = True
            result["reason"] = ("charging case no longer in the LEFT gripper "
                               "(check_initial.case_present false) — restage the case")

        return result

    def force_end(self, obs) -> bool:
        """Stop motion and await image votes when a terminal pair is available.

        Legacy behavior requires an observed release. With
        ``confirm_after_timeout``, a missed release edge can also enter the
        late-verdict ladder. Such a round uses only the current timeout pair,
        retires earlier frame/vote caches, and leaves ``released`` unchanged.
        The caller must hold motion until a verdict or its bounded wait ends;
        returning True does not imply success.
        """
        if not self._end_after_release or self._decided:
            return False
        if not self._released and not self.confirm_after_timeout:
            return False
        if not self._end_signaled:
            if not self._released:
                # No trustworthy release window: an older cached scene must
                # not decide this timeout. Retire its request keys as well as
                # its frames, so even late detector responses cannot leak in.
                self._frame_buf = []
                self._attempts_open = {}
                self._confirm_sent = 0
                self._succ_votes = 0
                self._fail_votes = 0
                self._since_release = 0
                self._epoch += 1
                self._buf_push(obs)
                if not self._frame_buf:
                    return False
            else:
                self._buf_push(obs)              # include the timeout-tick pair
            self._end_signaled = True
            self._since_end = 0
        return bool(self._frame_buf)

    def begin_background_verification(self, obs) -> bool:
        """Pin terminal image pairs for verdicts after VLA resumes motion."""
        if not self.confirm_after_timeout or not self._end_after_release:
            return False
        if self._background_pairs is not None:
            return True
        try:
            for side in (self.side, "left"):
                if not np.isfinite(gripper_width(obs, side=side)):
                    return False
            # Only the last pair is known to be the terminal scene; earlier
            # entries may precede retreat or show an adjustment. Repeated
            # background votes judge this same frozen terminal pair.
            pairs = ([self._frame_buf[-1]] if self._end_signaled and self._released and self._frame_buf else
                     [(self._cam_rgb(obs, f"{self.side}_wrist_camera"),
                       self._left_rgb(obs))])
            frozen = []
            for pair in pairs:
                copied = []
                for rgb in pair:
                    if rgb is None:
                        return False
                    rgb = np.array(rgb, copy=True)
                    if rgb.ndim != 3 or rgb.shape[-1] != 3 or not all(rgb.shape) \
                            or not np.all(np.isfinite(rgb)):
                        return False
                    copied.append(rgb)
                frozen.append(tuple(copied))
        except (KeyError, TypeError, ValueError, IndexError):
            return False
        import time as _t
        from uuid import uuid4
        self._epoch += 1
        self._background_namespace = uuid4().int
        self._background_pairs = frozen
        self._background_started_at = _t.monotonic()
        return True

    def poll_background_verification(self) -> dict:
        """Poll namespaced image requests without running the motion verifier."""
        result = {"success": False, "failure": False,
                  "end_pending": self._background_pairs is not None, "reason": ""}
        if self._background_pairs is None:
            return result
        if self._background_result is not None:
            return dict(self._background_result)
        import time as _t
        now = _t.monotonic()
        if self._background_sent < min(6, self.confirm_retries):
            k = self._background_sent + 1
            due = now - self._background_started_at >= (k - 1) * 1.0
            if due and (k <= self.success_votes or not self._background_open):
                self._background_sent = k
                self._background_open[k] = now
        for k, issued in list(self._background_open.items()):
            key = self._background_namespace * 10 + k
            pair = self._background_pairs[(k - 1) % len(self._background_pairs)]
            try:
                reply = check_inserted(*pair, cam="left_wrist_camera", epoch=key)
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
            verdict = str(reply.get("result", "")) if fresh else None
            if verdict == "success":
                self._background_votes[0] += 1
                del self._background_open[k]
            elif verdict in ("not_done", "failed", "cannot_tell"):
                self._background_votes[1] += 1
                del self._background_open[k]
            elif now - issued >= max(self.lane_stale_s, self.attempt_timeout_ticks / 30.):
                del self._background_open[k]
        if self._background_votes[0] >= self.success_votes:
            result.update(success=True, end_pending=False,
                          reason="earbud seated in terminal wrist images")
        elif self._background_votes[1] >= self.majority_votes:
            result.update(failure=True, end_pending=False,
                          reason="earbud not confirmed seated in terminal wrist images")
        if result["success"] or result["failure"]:
            self._background_result = dict(result)
        return result

    def _reset(self):
        self._prev_width = None
        self._released = False
        self._decided = False
        self._decided_success = False
        self._decided_reason = ""
        self._held_seen = False
        self._held_wait = 0
        self._since_release = 0
        self._confirm_sent = 0
        self._attempts_open = {}       # attempt number -> age in ticks
        self._succ_votes = 0
        self._fail_votes = 0
        self._case_false_verdicts = 0
        self._case_false_ticks = 0
        self._case_seen_tmono = None
        self._case_silent = 0
        # fast-end state (user 2026-08-15)
        self._release_round = 0        # bumps on every re-grasp un-latch
        self._end_signaled = False
        self._since_end = 0
        self._post_release_ticks = 0   # countdown runs from the RELEASE edge
        self._retreat_seen = False     # one-time |dq| corroboration latch
        self._joints_seen = False
        self._hand_empty = False
        self._release_q = None         # right joints at the release edge
        self._release_t = None         # monotonic time of the release edge
        self._frame_buf = []           # buffered (right, left) end-of-rollout pairs
        self._background_pairs = None
        self._background_namespace = None
        self._background_started_at = None
        self._background_sent = 0
        self._background_open = {}
        self._background_votes = [0, 0]
        self._background_result = None
        self._epoch += 1
