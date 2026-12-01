class EarbudInsertSelector:
    """VLA -> RL entry for the right-arm earbud insert — GRASP-MOMENT entry
    (user rule 2026-08-14 dry-run: "the hovering time is very short — the
    moment the right arm successfully grasps the first earbud, switch to
    SubRL_insert_left"). The sub-task is grasp->carry->insert; RL takes over
    as soon as the bud is in the fins, so no fast hover-timing signal is
    needed and VLM latency (~4-9 s verdict lag) stops mattering:

      proprio CANDIDATE (30 Hz, instant): right width IN the held band
      [0.08, 0.30] AND STABLE (|dw| < 0.02/tick) — a closing sweep passes
      THROUGH the band (air-grasp ends near 0), a real grasp parks inside;
      image CONFIRM (user rule, dry-run 3 21:09: the VLA grasped the
      CHARGING CASE and proprio-only entry fired — "use wrist cameras to
      decide"): each candidate grasp triggers an event-keyed
      check_held_fast call on ITS OWN right-wrist frame (~3-4 s verdict,
      retried on the lane throttle while the candidate persists). Entry
      ONLY on held=True; held=False rejects the candidate until the width
      leaves the band and a new grasp parks. No verdict -> no entry
      (image-decided, fail-safe);
      image VETO (latched initial lane): a fresh verdict saying
      case_present=False or case_empty=False blocks (left-bud-first
      ordering guard); silence there does not block — held-confirm is the
      mandatory image gate.

    The VLM 'held' / 'above_case' answers are NOT entry gates anymore (their
    latency lost the 20:35 dry-run: 3 grasp->insert cycles, zero entries);
    they keep flowing on the lane for the verifier's liveness watch and the
    offline audit.

    No RL->VLA exit here: the verifier owns every exit (success / failure /
    timeout); this selector only proposes entries.
    """

    LATCH_S = 30.0     # max age of the latched case verdict (lane cadence
    # is ~4-9 s; 30 s tolerates a slow call + the human-reset gap while
    # still going silent when the VLM is actually down)

    STABLE_DW = 0.02   # max per-tick width change inside the held band

    # BROAD held band = "the gripper closed on SOMETHING" (user 2026-08-14
    # 22:57: no width range for bud-vs-case discrimination — the VLM judges
    # the object when it answers, and a wrong-object entry is acceptable:
    # the human supervises and restarts). Open = 1.0, full-close-on-air
    # ends near 0 — the band only excludes those two.
    BUD_W_MIN = 0.08
    BUD_W_MAX = 0.30

    # proprio FALLBACK (proxy flaps in multi-minute windows, 21:17 session:
    # every call 403'd): if the candidate persists this long with NO verdict
    # at all, enter on the tight band alone. An explicit held=False verdict
    # still rejects — the fallback only covers lane silence. 120 ticks = 4 s
    # (22:52 session: the VLA's grasp->release window was ~5.5 s and a slow
    # verdict + the old 6 s fallback both missed it; the tight band already
    # excludes the case by geometry, so a 4 s fallback is sound).
    CONFIRM_TIMEOUT_TICKS = 120

    def __init__(self, side: str = "right", start_frames: int = 10, success_frames: int = 75,
                 lift_m: float = 0.0, center_frac: float = 0.45,
                 approach_z_min: float = 0.33, approach_z_max: float = 0.46,
                 region=None, strict_wrist: bool = True, confirm_veto: bool = False,
                 stand_veto: bool = False, stand_veto_latch_s: float = 1.0,
                 zone=None, latch_s: float = None,
                 bud_width_min: float = None, bud_width_max: float = None,
                 confirm_timeout_ticks: int = None, allow_width_fallback: bool = True):
        self.side = str(side)
        self.start_frames = max(1, int(start_frames))
        self.success_frames = int(success_frames)   # protocol compat (no rl exit)
        self.lift_m = float(lift_m)
        self.center_frac = float(center_frac)
        self.zone = tuple(zone) if zone is not None else None   # accepted, UNUSED
        self.latch_s = float(latch_s) if latch_s is not None else self.LATCH_S
        self.bud_width_min = float(bud_width_min) if bud_width_min is not None else self.BUD_W_MIN
        self.bud_width_max = float(bud_width_max) if bud_width_max is not None else self.BUD_W_MAX
        self.confirm_timeout_ticks = (int(confirm_timeout_ticks)
                                      if confirm_timeout_ticks is not None
                                      else self.CONFIRM_TIMEOUT_TICKS)
        self.allow_width_fallback = bool(allow_width_fallback)
        # remaining ctor names accepted for factory-forwarding compat
        self.approach_z_min = float(approach_z_min)
        self.approach_z_max = float(approach_z_max)
        self.region = region
        self.strict_wrist = bool(strict_wrist)
        self.confirm_veto = bool(confirm_veto)
        self.stand_veto = bool(stand_veto)
        self.stand_veto_latch_s = float(stand_veto_latch_s)
        self._mode = None
        self._above_count = 0
        self._prev_width = None
        self._last_block_log = 0.0
        self._cand_id = 0            # increments at each new band-park
        self._cand_active = False
        self._cand_rejected = False
        self._band_ticks = 0
        self._cand_age = 0

    def reset_entry(self):
        """Rearm a staged attempt without inheriting a previous rejection."""
        self._mode = None
        self._above_count = 0
        self._prev_width = None
        self._cand_active = False
        self._cand_rejected = False
        self._band_ticks = 0
        self._cand_age = 0

    def _initial(self, obs):
        """check_initial verdict (or None: lane missing/silent/errored)."""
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

    def select(self, obs: dict, mode: str):
        if mode != self._mode:
            self._mode = mode
            self._above_count = 0
            self._prev_width = None
            self._cand_active = False
            self._cand_rejected = False
            self._band_ticks = 0
            self._cand_age = 0
        if mode != "vla":
            return None
        # WARM the initial-state lane from the first approach tick (the call
        # is throttled + cached inside the detector).
        self._initial(obs)
        if self._entry_state(obs):
            self._above_count += 1
        else:
            self._above_count = 0
        if self._above_count >= self.start_frames:
            return "rl"
        return None

    def _right_rgb(self, obs):
        try:
            return obs[f"{self.side}_wrist_camera"]["images"].get(
                "rgb_hd", obs[f"{self.side}_wrist_camera"]["images"]["rgb"])
        except Exception:
            return None

    FRESH_VERDICT_S = 4.0   # a held=True older than this is pre-release
    # residue (after HUMAN->VLA the cached positive from the LAST grasp
    # must not instant-fire the NEW approach)

    def _entry_state(self, obs: dict) -> bool:
        """SIMPLE one-model entry (user 2026-08-14 23:30: "SAM3 should
        detect earbuds in gripper, then switch to rl"): the held-confirm
        lane polls CONTINUOUSLY on the current right-wrist frame (throttled
        inside); entry = width in the band (gripper closed on something —
        blocks the bud-on-table-under-open-gripper false fire) AND a FRESH
        held=True verdict. No candidate machinery, no stability window."""
        try:
            width = gripper_width(obs, side=self.side)
        except Exception:
            return False
        if not (self.bud_width_min <= width <= self.bud_width_max):
            self._cand_rejected = False        # band left: rejection clears
            self._cand_age = 0
            return False
        self._cand_age += 1                    # ticks in band (fallback timer)
        if self._cand_rejected:
            return False
        try:
            _hf = check_held_fast
        except NameError:
            _hf = None
        if _hf is None:
            self._log_block("check_held_fast lane not wired (no detector)")
            return False
        rgb = self._right_rgb(obs)
        if rgb is None:
            return False
        try:
            hv = _hf(rgb)
        except Exception:
            hv = None
        stale = False
        if hv is not None:
            t = hv.get("t_mono")
            if t is not None:
                try:
                    import time as _t
                    stale = (_t.monotonic() - float(t)) > self.FRESH_VERDICT_S
                except Exception:
                    stale = False
        if hv is None or stale:
            # STALE counts as SILENCE (run 00:05 2026-08-16 forensics): the
            # old stale branch blocked WITHOUT arming the fallback timer —
            # SAM3 answering once and then going quiet blocked the entry
            # forever, where pure silence would have fallen back in 3 s.
            # Only a FRESH verdict may block; no fresh verdict for
            # confirm_timeout_ticks -> the width band alone vouches.
            if self.allow_width_fallback and self._cand_age >= self.confirm_timeout_ticks:
                self._log_block("held-confirm %s %d ticks — entering on "
                                "the width band (proprio fallback)"
                                % ("stale" if stale else "silent", self._cand_age))
                return True
            self._log_block("held verdict stale — waiting for a fresh one"
                            if stale else "held-confirm verdict pending")
            return False
        if not hv.get("held"):
            if hv.get("src") == "sam3":
                self._log_block("SAM3: no earbud in the grip yet — polling")
                return False
            self._cand_rejected = True         # VLM verdict: wait for band exit
            self._log_block("VLM: not an earbud in the gripper — entry rejected")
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
            logger.info("[selector] width gate passes, entry BLOCKED by {}", reason)
        except Exception:
            pass
