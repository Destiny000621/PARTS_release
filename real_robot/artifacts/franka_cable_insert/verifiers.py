# CableInsertVerifiers — success labeling for the insert RL segment
# (exec'd — NO imports; injected: np, gripper_width, wrist_rgb, seated_held_vote,
# start_vote + the rest of primitives).
#
# VISION-ONLY success (user rule 2026-09-03 session 4): the gripper state plays NO
# part in the success verdict — the policy can seat the plug and keep gripping it.
# Voting arms only after a real INSERT STROKE (sustained seat-depth dwell near the
# port — see the gate comment below); then a pair-diff gemini vote runs on the
# CROPPED wrist view: image 1 = the attempt's ENTRY frame (which ports were
# already occupied), image 2 = the LIVE frame, prompt = SEATED_HELD (fully-in-port
# counts even with the gripper attached; port-mouth hovering does not).
#
#   >= success_votes CONSECUTIVE "success" verdicts (2nd uses the decorrelated
#     confirm prompt, arm NEVER frozen mid-episode) -> PROVISIONAL success; the
#     home-view corroboration after the auto re-home finalizes the reward
#   "not_done" mid-episode -> keep trying (never a failure)
#   failures: the agent's 60 s timeout (reward 0), a home-view veto, and the
#     operator's [0] key
#
# Lane mechanics (ep2 lesson): STABLE cache key per request cycle — the seq bumps
# only after a verdict is consumed; the detector's vlm throttle (~4 s) paces the
# polling; each issue snapshots the CURRENT wrist frame. Verdicts print to the
# console and land with their input frames in the perception audit.
#
# start_ok / scene_ready (RESET->VLA and HUMAN resume): gemini start-state confirm
# (cable back in the RIGHT router), queried only while the gripper is open — that
# width read is a polling-cost heuristic, not part of any success judgment.


class CableInsertVerifiers:
    def __init__(
        self,
        success_votes=2,  # consecutive seated verdicts on distinct frames
        warmup_ticks=60,  # no voting in the first ~2 s (entry frame settles)
        home_corroboration=True,  # seat verdict is PROVISIONAL until the home-view vote
        home_grace_ticks=450,  # ~15 s of home-lane silence -> keep provisional success
        stroke_hold_ticks=45,  # ~1.5 s sustained seat-depth dwell arms the voting
        stroke_z_margin=0.001,  # arm depth: z <= port_z + this (mined 2026-09-04)
        stroke_xy_mm=50.0,  # ... while within this xy radius of the port cluster
    ):
        self.success_votes = int(success_votes)
        self.warmup_ticks = int(warmup_ticks)
        self.home_corroboration = bool(home_corroboration)
        self.home_grace_ticks = int(home_grace_ticks)
        self.stroke_hold_ticks = int(stroke_hold_ticks)
        self.stroke_z_margin = float(stroke_z_margin)
        self.stroke_xy_mm = float(stroke_xy_mm)
        self.home_settled = False  # stamped by the agent while the RESET homing runs
        self._epoch = 0
        self._reset_state()

    def _reset_state(self):
        self._t = 0
        self._stroke_seen = False  # sustained seat-depth dwell near the port observed
        self._low_ticks = 0  # consecutive ticks at seat depth within the xy radius
        self._entry_frame = None  # pair-diff baseline: ports occupied at attempt start
        self._seq = 0  # stable-until-consumed vote-lane key
        self._success_streak = 0
        self._pending_confirm = False  # 1 success seen -> freeze arm, await confirmation
        self._sticky = None  # "success" once decided (until _reset)
        self._timeout_mode = False  # agent called force_end; grace window is running
        self._entry_frame_full = None  # uncropped twin of the entry frame (home lane)
        self._provisional = False  # seat votes passed; home-view corroboration pending
        self._home_verdict = None  # "success" | "not_done" | "unconfirmed" once decided
        self._home_seq = 0  # home-corroboration lane (stable-key consumption)
        self._home_ticks = 0  # ticks with home_settled while awaiting the verdict
        self.home_settled = False
        self._start_seq = 0  # start-state lane (stable-key consumption)
        self._start_verdict = None
        self._start_verdict_t = -(10**9)

    def _reset(self):
        """Agent-driven: new episode — retire every cached verdict."""
        self._epoch += 1
        self._reset_state()

    def force_end(self, obs):
        """Agent-driven at the RL timeout: keep the continuous vote running through
        the grace window (end_pending holds the arm frozen) in case the seat landed
        moments before the budget expired. Returns True while undecided.

        No insert stroke ever seen -> nothing to judge (voting never armed): return
        False so the agent finalizes timeout 0 IMMEDIATELY instead of freezing
        through the whole grace window (session 7: 1800 + 1200 = 3001-step episode).
        """
        if self._sticky is not None or not self._stroke_seen:
            return False
        self._timeout_mode = True
        return self._entry_frame is not None

    def evaluate(self, obs):
        # The agent sets self.mode to the current phase before each call; offline
        # benches that don't set it default to "rl".
        mode = getattr(self, "mode", "rl")
        self._t += 1
        out = {
            "start_ok": False,  # fail-closed: only the VLM start confirm sets it
            "scene_ready": False,
            "success": False,
            "success_provisional": False,  # seat votes passed; reward awaits home view
            "failure": False,
            "unrecoverable": False,
            "released": False,  # gripper state is deliberately unused (vision-only)
            # NO mid-episode freeze (user rule 2026-09-04 session 9): the old
            # success-suspect freeze stalled the arm ~5 s on every spurious first
            # vote. The confirm vote now runs on live frames while the policy
            # keeps acting; the home-view corroboration is the final arbiter.
            # end_pending only holds the arm during the force_end grace window.
            "end_pending": bool(self._timeout_mode and self._sticky is None),
            "reason": "",
        }

        # Sticky verdict survives until the consumer resets us.
        if self._sticky == "success":
            out["success"] = True
            out["end_pending"] = False
            return out

        # HOME-VIEW CORROBORATION (2026-09-04, FP class #3): the seat votes passed
        # but the verdict is provisional — the agent has moved to RESET, the
        # gripper opened and the arm is homing. A truly seated plug survives that;
        # an aligned one drops. One decisive vote from the SETTLED home view
        # (entry frame vs home frame) finalizes the reward; prolonged lane silence
        # falls back to the provisional success (tagged for audit) rather than
        # zeroing a genuine seat on a VLM outage.
        if self._provisional and mode == "reset":
            out["end_pending"] = False
            if self._home_verdict is None and getattr(self, "home_settled", False):
                self._home_ticks += 1
                # UNCROPPED frames (user rule 2026-09-04: verifier may use the
                # full wrist view; the wcrop box excludes the left router from
                # the home view). Cropped fallback if the loader lacks the accessor.
                entry = self._entry_frame_full if self._entry_frame_full is not None else self._entry_frame
                if entry is None:
                    self._home_verdict = "unconfirmed"
                else:
                    live = wrist_rgb_full(obs) if wrist_rgb_full is not None else wrist_rgb(obs)
                    if live is not None:
                        v = seated_home_vote(
                            entry, live, epoch=self._epoch * 100000 + self._home_seq
                        )
                        if v is not None:
                            self._home_seq += 1
                            r = v.get("result")
                            print(f"[CableInsertVerifiers] home-view corroboration: {r}")
                            if r in ("success", "not_done"):
                                self._home_verdict = r
                    if self._home_verdict is None and self._home_ticks > self.home_grace_ticks:
                        self._home_verdict = "unconfirmed"
                        print(
                            "[CableInsertVerifiers] home lane undecided after grace — "
                            "keeping provisional success (audit outcome)"
                        )
            out["home_verdict"] = self._home_verdict
            return out  # start gate stays closed until the verdict is consumed

        # RESET/HUMAN start-state gate (never during RL — saves gateway calls and
        # keeps the two judgments from ever seeing each other's frames).
        if mode in ("reset", "human"):
            try:
                width = gripper_width(obs)
            except Exception:
                width = None
            if width is not None and width > 0.85:
                sv = start_vote(obs, epoch=self._epoch * 100000 + self._start_seq)
                if sv is not None:
                    self._start_seq += 1
                    self._start_verdict = sv.get("result")
                    self._start_verdict_t = self._t
                fresh = (self._t - self._start_verdict_t) <= 300
                out["start_ok"] = bool(fresh and self._start_verdict == "ready")
            out["scene_ready"] = out["start_ok"]
            return out

        if mode != "rl":
            return out  # no seat voting outside the RL phase

        # Provisional already raised: keep signalling it until the agent routes
        # the episode into RESET (normally the same tick).
        if self._provisional:
            out["success_provisional"] = True
            out["end_pending"] = False
            return out

        # Entry frame: the first clean wrist frame of the RL attempt (the agent
        # resets us at RL entry, so this is the just-unplugged view).
        if self._entry_frame is None:
            frame = wrist_rgb(obs)
            if frame is not None:
                self._entry_frame = frame
                # Full-frame twin for the home-view corroboration (the wcrop box
                # excludes the left router from the home view).
                if wrist_rgb_full is not None:
                    self._entry_frame_full = wrist_rgb_full(obs)
            return out

        # INSERT-STROKE GATE v2 (user rule 2026-09-04 session 9): the absolute-z
        # band (port_z + 2.5 cm) armed at RL ENTRY — the whole workspace sits in
        # it — so hovering episodes got vote spam. Mined separation: TRUE seats
        # dwell at z <= port_z + 1 mm for 45+ ticks (runs 45-230) while mouth
        # hovers bounce off it (8/10 failures never sustain it; the 2 mouth-
        # pressers that do are caught by the votes + home corroboration). The xy
        # radius keeps the just-unplugged pose at the RIGHT router (also low)
        # from arming the gate. Latched once so post-seat lifting keeps voting.
        if not self._stroke_seen:
            low = False
            try:
                p = ee_pos(obs)
                xy_mm = float(np.linalg.norm(p[:2] - PORT_CENTER[:2])) * 1000.0
                low = xy_mm <= self.stroke_xy_mm and p[2] <= (
                    float(PORT_CENTER[2]) + self.stroke_z_margin
                )
            except Exception:
                low = False
            self._low_ticks = self._low_ticks + 1 if low else 0
            if self._low_ticks >= self.stroke_hold_ticks:
                self._stroke_seen = True
                print(
                    "[CableInsertVerifiers] insert stroke detected "
                    "(sustained seat-depth dwell) — seat voting armed"
                )
            else:
                return out

        # Continuous vision-only seat vote (throttled inside the detector; the
        # frame snapshot happens at issue time, so each vote sees the live view).
        if self._t >= self.warmup_ticks:
            live = wrist_rgb(obs)
            if live is not None:
                # Confirmation uses a DIFFERENTLY-PHRASED prompt (session 6: a
                # shallow angle fooled the same prompt twice on the frozen view).
                vote_fn = seated_confirm_vote if self._pending_confirm else seated_held_vote
                v = vote_fn(self._entry_frame, live, epoch=self._epoch * 100000 + self._seq)
                if v is not None:
                    self._seq += 1
                    result = v.get("result")
                    print(f"[CableInsertVerifiers] seat verdict: {result}")
                    if result == "success":
                        self._success_streak += 1
                        if self._success_streak == 1:
                            self._pending_confirm = True  # decorrelated confirm prompt next
                            print("[CableInsertVerifiers] seat suspected — confirm vote next")
                    elif result == "not_done":
                        if self._pending_confirm:
                            print("[CableInsertVerifiers] confirm rejected — resuming")
                        self._success_streak = 0
                        self._pending_confirm = False
                    # cannot_tell / parse noise: streak and pending unchanged
                    if self._success_streak >= self.success_votes:
                        if self.home_corroboration:
                            # PROVISIONAL: reward is finalized only after the
                            # home-view corroboration (the reset's open+home is a
                            # free release-and-retreat test).
                            self._provisional = True
                            self._pending_confirm = False
                            out["success_provisional"] = True
                            out["reason"] = (
                                f"vlm {self._success_streak} seated votes "
                                "(home-view corroboration pending)"
                            )
                        else:
                            self._sticky = "success"
                            out["success"] = True
                            out["reason"] = f"vlm {self._success_streak} seated votes (confirmed)"
        out["end_pending"] = bool(
            self._timeout_mode and self._sticky is None and not self._provisional
        )
        if self._sticky == "success":
            out["end_pending"] = False
        return out
