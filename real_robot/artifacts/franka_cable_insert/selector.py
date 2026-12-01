# CableInsertSelector — sub-task ENTRY decision (exec'd — NO imports).
#
# User rule 2026-09-03: switch VLA -> RL the moment the gripper has UNPLUGGED the
# cable from the right router's port:
#   proprio gate:  cable_held (gripper width band — "the gripper can tell it")
#   image gate:    gemini unplug confirm on the CROPPED wrist view ("use wrist
#                  camera to confirm") — the hard case is the grasp moment, when
#                  the gripper already holds the cable but the plug is STILL
#                  SEATED in the port; only the VLM can distinguish that.
#
# DISPLACEMENT GATE (benched 2026-09-03): gemini is 14/14 on clear frames (plug
# fully seated at grasp; carrying well clear) but unreliable in the 15-60 mm
# extraction boundary (occluded half-out close-ups). An RJ45 plug is ~20 mm deep,
# so the EE having moved >= min_extract_mm since the width first entered the held
# band means the plug is physically out — the VLM then only votes on the clear
# post-extraction views. Entry = held AND displaced AND VLM-confirmed.
#
# Lane semantics (YAM earbud rules): an explicit "still_plugged" ALWAYS blocks;
# lane silence blocks in strict mode (eval, fail-closed) and falls back to the
# held+displaced gates after confirm_timeout_ticks in training. The VLM lane's
# cache epoch rolls every refresh_ticks so a stale verdict cannot decide forever.
#
# Injected: cable_held, unplug_vote, ee_pos, in_zone, np (+ the rest of primitives).


class CableInsertSelector:
    def __init__(
        self,
        start_frames=5,
        strict_image=False,
        require_image=True,  # False (training fast-entry 2026-09-04): held+displaced
        #   alone admits entry — the VLM lane never BLOCKS on silence, it can only
        #   veto with a fresh post-clearance still_plugged. An RJ45 is ~20 mm deep,
        #   so width-held + min_extract_mm of travel IS the unplug; the ~2 s/vote
        #   VLM confirm was costing 4-6 s of entry latency.
        confirm_timeout_ticks=90,  # ~3 s: held+displaced is physical ground truth
        refresh_ticks=60,
        min_extract_mm=40.0,  # plug is ~20 mm deep; 40 mm is already clear

        require_zone=False,
        log_block_every_ticks=90,
    ):
        self.start_frames = int(start_frames)
        self.strict_image = bool(strict_image)
        self.require_image = bool(require_image) or self.strict_image
        self.confirm_timeout_ticks = int(confirm_timeout_ticks)
        self.refresh_ticks = int(refresh_ticks)
        self.min_extract_mm = float(min_extract_mm)
        self.require_zone = bool(require_zone)
        self.log_block_every_ticks = int(log_block_every_ticks)
        self._mode = None
        self._t = 0
        self._epoch = 0
        self._streak = 0
        self._proprio_ticks = 0
        self._block_ticks = 0
        self._grasp_pos = None  # EE xyz when the width first entered the held band
        # Verdict consumption (2026-09-03 ep2 fix): the cache key must stay STABLE
        # until the round-trip lands — a time-rolling epoch outran the ~2-3.5 s VLM
        # latency, so every verdict arrived under an abandoned key and the lane read
        # as silent forever. seq bumps only AFTER a verdict is consumed; the consumed
        # verdict then holds for verdict_hold_ticks.
        self._lane_seq = 0
        self._verdict = None
        self._verdict_t = -(10**9)
        self.verdict_hold_ticks = 300  # ~10 s
        # Issue-time displacement tracking (2026-09-04 bug fix): a verdict's FRAME
        # is snapped when the request is ISSUED (right after the previous verdict
        # was consumed), but the old staleness check used the displacement at
        # CONSUMPTION — a still_plugged whose frame came from 3 mm (occluded
        # mid-extraction) but landed at 201 mm read as a fresh veto and blocked
        # entry for the whole override window.
        self._pending_issue_disp = 0.0
        self._verdict_issue_disp = 0.0

    def _log_block(self, reason):
        self._block_ticks += 1
        if self._block_ticks % self.log_block_every_ticks == 1:
            print(f"[CableInsertSelector] held but entry blocked: {reason}")

    def select(self, obs, mode):
        self._t += 1
        if mode != self._mode:  # reset all counters on any mode change
            self._mode = mode
            self._epoch += 1
            self._streak = 0
            self._proprio_ticks = 0
            self._lane_seq = 0
            self._verdict = None
            self._verdict_t = -(10**9)
            self._pending_issue_disp = 0.0
            self._verdict_issue_disp = 0.0
        if mode != "vla":
            return None

        held = cable_held(obs)
        if not held or (self.require_zone and not in_zone(obs)):
            self._streak = 0
            self._proprio_ticks = 0
            self._grasp_pos = None
            return None
        if self._grasp_pos is None:
            self._grasp_pos = ee_pos(obs).copy()
            self._pending_issue_disp = 0.0
        disp_mm = float(np.linalg.norm(ee_pos(obs) - self._grasp_pos)) * 1000.0

        # PRE-WARM (session 6 latency fix): query the unplug lane from the moment
        # the cable is held — during the 2-3 s of extraction — so a verdict is
        # already consumable when the displacement gate passes. Stable-key query;
        # consume when it lands, then re-issue fresh.
        v = unplug_vote(obs, epoch=self._epoch * 100000 + self._lane_seq)
        if v is not None:
            self._lane_seq += 1
            self._verdict = v.get("result")
            self._verdict_t = self._t
            # The consumed verdict's frame was snapped when ITS request was issued
            # — i.e. right after the PREVIOUS consumption — so the issue-time
            # displacement is what the frame actually shows.
            self._verdict_issue_disp = self._pending_issue_disp
            self._pending_issue_disp = disp_mm  # the next request starts now
            print(
                f"[CableInsertSelector] VLM verdict: {self._verdict} "
                f"(at {disp_mm:.0f} mm, frame ~{self._verdict_issue_disp:.0f} mm)"
            )
        fresh = (self._t - self._verdict_t) <= self.verdict_hold_ticks
        result = self._verdict if fresh else None
        # A still_plugged verdict whose FRAME predates port clearance is evidence
        # about the PAST (occluded mid-extraction views) — it must not veto entry
        # after clearance. Treat it as silence; the next verdict judges the
        # current state.
        if result == "still_plugged" and self._verdict_issue_disp < self.min_extract_mm:
            result = None

        if disp_mm < self.min_extract_mm:
            self._streak = 0
            self._log_block(f"plug not clear of the port yet ({disp_mm:.0f} mm since grasp)")
            return None
        self._proprio_ticks += 1

        if result == "still_plugged":
            # Explicit veto — but held+displaced is physical ground truth (an RJ45 is
            # ~20 mm deep; the EE is >= min_extract_mm past the grasp), so in training
            # a persistently wrong veto yields to proprio after confirm_timeout_ticks
            # (the disagreeing frames are in the perception audit for grading). Eval
            # (strict) keeps the hard veto.
            if self.strict_image or self._proprio_ticks < self.confirm_timeout_ticks:
                self._streak = 0
                self._log_block("VLM: plug still seated in the port")
                return None
            self._log_block("VLM still vetoing but held+displaced sustained — proprio wins")
        elif result != "unplugged":  # silence / cannot_tell
            if self.strict_image:
                self._streak = 0
                self._log_block("unplug lane silent (strict mode: fail-closed)")
                return None
            if self.require_image and self._proprio_ticks < self.confirm_timeout_ticks:
                self._log_block("unplug lane silent (waiting before width-band fallback)")
                return None
            # require_image False (training fast-entry): held + displaced is the
            # unplug — lane silence never blocks; only a fresh post-clearance
            # still_plugged veto (handled above) can delay entry.

        self._streak += 1
        if self._streak >= self.start_frames:
            self._streak = 0
            return "rl"
        return None
