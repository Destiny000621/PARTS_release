class LegoGraspReset:
    """EAP inverse of the lego grasp+stable-lift sub-task (user spec 2026-08-10):
    after a verified success (brick held, 1 s stable lift) place the brick back
    with the selected arm. In-place mode lowers at its current XY; legacy right
    mode samples a random location on the calibrated right table.
    Carry -> untwist -> lower to the LIVE grasp height
    (place_z, plumbed from the verifier) -> release on reached/contact ->
    retract above the selector's approach window.

    Differences from VialsGraspReset, all object/platform-driven:
      - RANDOM TARGET = area-weighted uniform over the PLACE_REGIONS union
        (not pickup +/- 3 cm): the
        vial rule guarded tip-over on release, which bricks don't have. The
        carry stall-escape (place HERE on a constrained target) is retained, so
        an unreachable sample degrades gracefully.
      - RELEASE IS PROPRIO (reached place_z / contact stall): no lingbot height
        gate, no VLM confirm — a brick released ~1 cm up cannot tip, and SAM3
        (the only backend on this task) has no metric height. The tilt gate
        stays: never open a twisted wrist at height.
      - NO fallen watch (bricks cannot fall over). Carry-drop detection stays,
        both modalities: full-close width collapse (the carry commands cmd 0.0,
        where FlexPoint proprio DOES separate held vs empty) or sustained
        all-camera not-found.
      - Gripper commands are FlexPoint-normalized: the injected control's
        open/close primitives carry the calibrated values (open 1.0 via the
        config's gripper_open_cmd — NEVER the vial-era 2.2).
    """

    # Right-TABLE placement region, link_6 xy, right-arm base frame — an
    # L-SHAPED UNION of two rects, USER-TRACED 2026-08-11 (teleop perimeter
    # demo 20260811_202358_right_table_range, near-table band z~0.144):
    # traced envelope x [0.16, 0.56] / y [-0.22, 0.30] with the BIN CORNER
    # (x > ~0.43, y > ~0.10 — eval bin-opens at x 0.53-0.59, y 0.17-0.44)
    # cut out. Placement keeps ~2 cm inside the traced edges. Sampling is
    # area-weighted uniform over the union; constrained far targets degrade
    # gracefully via the carry stall-escape (place-here).
    # SHRUNK 2026-08-19 (user: "The auto-policy's reset area is too large:
    # choose smaller x, y") from the full traced L-union
    # A(0.19,0.42,-0.19,0.26)+B(0.42,0.53,-0.14,0.08) to one compact central
    # patch — well inside the traced table, ~7 cm clear of the bin corner
    # (x>0.43, y>0.10) and of every table edge. Used by the random put-back
    # and the carry stall-escape only. In-place placement uses its separately
    # configured physical-side place_region; it never samples this patch.
    PLACE_REGIONS = (
        (0.22, 0.36, -0.10, 0.14),   # compact center of the right table
    )
    # 0.12 -> 0.08 (user 2026-08-19 run 033201: "the auto-reset policy lift the
    # gripper too much") — 8 cm above the table still clears a lying brick
    # (~2 cm) with margin while keeping the whole reset ride visibly lower.
    CARRY_Z_OFF = 0.08
    # Fallback lowering target when no live place_z exists: brick top ~1 cm
    # above the table -> link_6 at table_z + ~0.02 releases the held brick just
    # above the surface (demo closes ran table_z + 0.003..0.009).
    LOWER_Z_OFF = 0.020
    # place_z contamination rail: live closes run table_z + 0.003..0.009; a
    # captured z above table_z + 0.10 is a mid-lift re-close, never a table grasp.
    PLACE_Z_BAND = 0.10
    # Post-release retract ABOVE the selector approach window (approach_z_max
    # 0.10) AND above CARRY height (2026-08-11 review: the done() band floor
    # RAISE-0.015 must sit clear of carry so an open gripper at carry height
    # post-drop can never satisfy done without a restage). Lowered 0.16 -> 0.12
    # with carry 0.12 -> 0.08 (user 2026-08-19: raise to ~0.29 abs was too
    # high): floor 0.105 > carry 0.08 keeps the ordering, 0.12 > approach_z_max
    # 0.10 keeps RL starting above the entry window, absolute peak ~0.25.
    RAISE_Z_OFF = 0.12
    DONE_Z_CAP = 0.20
    # Carry drop-decision debounce (2026-08-11): one tick of missing/short
    # joint_eff (CAN hiccup) made gripper_holding False and carry->stage->open
    # ran the SAME tick with the same faulty obs — dropping a long-axis hold.
    # ~0.27 s of sustained not-held is required before staging.
    NOT_HELD_FRAMES = 8
    # empty-closed unrecoverable debounce (2026-08-11): the check phase itself
    # full-closes an empty gripper for ~0.5 s on failed-episode entries — the
    # single-tick verdict escalated restageable scenes. Sustained ~1.5 s with
    # >=2 corroborating views is required; the stage phase reopens the gripper
    # within ~0.7 s on the legit path, so it can never accumulate.
    EMPTY_CLOSED_FRAMES = 45
    XY_TOL = 0.012
    MAX_STEPS = 900                   # ~30 s @30 Hz; exceeded -> failed=True -> Call-Human

    def __init__(self, seed=None, noop_when_empty: bool = False,
                 place_in_place: bool = False, side: str = "right", place_region=None):
        if side not in ("left", "right"):
            raise ValueError("side must be 'left' or 'right'")
        if side == "left" and not place_in_place:
            raise ValueError("left LEGO reset requires place_in_place; random targets are right-calibrated")
        self.side = side
        self.other_side = "left" if side == "right" else "right"
        self.wrist_camera = f"{side}_wrist_camera"
        self.other_wrist_camera = f"{self.other_side}_wrist_camera"
        self._cameras = (self.wrist_camera, "head_camera", self.other_wrist_camera)
        # Explicitly supplied in the selected arm's own FK/base frame. Never
        # infer a left workspace from the right-arm random placement patch.
        # None disables this optional XY gate (including human dual training).
        self.place_region = None
        if place_region is not None:
            try:
                regions = np.asarray(place_region, dtype=float)
            except (TypeError, ValueError) as exc:
                raise ValueError("place_region must be a finite rectangle or union of rectangles") from exc
            if regions.shape == (4,):
                regions = regions.reshape(1, 4)
            if (regions.ndim != 2 or regions.shape[1] != 4 or not len(regions)
                    or not np.isfinite(regions).all()
                    or np.any(regions[:, 0] >= regions[:, 1])
                    or np.any(regions[:, 2] >= regions[:, 3])):
                raise ValueError("place_region must contain finite (x0,x1,y0,y1) rectangles with increasing bounds")
            self.place_region = tuple(tuple(float(v) for v in rect) for rect in regions)
        self._rng = np.random.default_rng(seed)   # None -> OS entropy (per-run placements)
        # FAILED-GRASP FAST PATH (user 2026-08-19: "If the rl_grasping failed,
        # in fact no reset needed, as the lego is still on the table for next
        # grasping"): when the 0.5 s full-close check finds NOTHING held, skip
        # the open+raise restage entirely — reopen in place and hand straight
        # back to RL (no raise, no xy motion; the RL-entry gate re-verifies
        # the scene anyway). A hold the image verifier missed still reads held
        # at full close and gets the complete carry/place-back. Default False
        # preserves the historical stage path.
        self.noop_when_empty = bool(noop_when_empty)
        # IN-PLACE PLACE-BACK (user 2026-08-19: "The auto-reset policy is not
        # smoothy at all, it just needs to lower down the gripper to put back
        # legos"): after a SUCCESS the arm already hovers ~5-7 cm above the
        # grasp point, so skip the carry-to-random-xy entirely — lower straight
        # down at the CURRENT xy to place_z, release, done in place (no raise;
        # the failed-grasp noop done path is reused). Scene diversity then
        # comes from pi0.5 picking different bricks, not from the reset.
        # Default False keeps the random put-back.
        self.place_in_place = bool(place_in_place)
        # STALL RESTAGE (2026-08-19 forensics): pi0.5 has an absorbing park pose
        # (measured (0.273,0.003,0.140), gripper open, 21.8 s with 2.8 mm of EE
        # motion). The agent sets this flag when its no-progress watchdog ends an
        # RL episode; the reset then takes the FULL stage path (open + retract to
        # RAISE_Z_OFF) instead of the zero-motion noop, so the next RL entry sees
        # a genuinely different observation. Cleared on every reset().
        self.force_restage = False
        # LIVE grasp height (link_6 z at the verifier's close-attempt rising
        # edge), plumbed by the agent on each RESET entry. THE release waypoint:
        # same FK frame, reachable by construction.
        self.place_z = None
        self.reset()

    def reset(self) -> None:
        # Set by the agent AFTER reset() only when this attempt's success has
        # already been confirmed. Never let a previous label cross episodes.
        self.confirmed_success = False
        self.phase = "check"
        self.failed = False
        self.steps = 0
        self._check_ticks = 0
        self.release_steps = 0
        self._carry_lost_frames = 0
        self._carry_last_d = None
        self._carry_stall = 0
        self._lower_last_z = None
        self._lower_stall = 0
        self._lower_retargeted = False
        self._unrec_lost = 0
        self._unrec_empty = 0
        self._not_held_frames = 0
        self._done_streak = 0
        self._noop_done = False
        self._released_in_place = False
        self._opening = False      # opening-ramp guard (see _held_now)
        self._untwist_ticks = 0    # bounded untwist pause (see the lower phase)
        self.force_restage = False
        self._untwisting = False
        self.fail_reason = None
        self._target_xy = None        # sampled over the PLACE_REGIONS union in act()

    # -- helpers --------------------------------------------------------------
    def _detect(self, obs: dict, cam: str):
        try:
            rgb = obs[cam]["images"].get("rgb_hd", obs[cam]["images"]["rgb"])
        except Exception:
            return None
        try:
            return detect_vial(rgb, cam=cam)
        except TypeError:
            return detect_vial(rgb)
        except Exception:
            return None

    def _held_now(self, obs) -> bool:
        """Proprio held check under the carry's FULL-CLOSE command (cmd 0.0),
        where FlexPoint width+effort separate (demo: width 0.009-0.011 or ~0.20
        with eff 0.93-1.11 holding; empty collapse ~0.00). Unreadable proprio ->
        assume held (never open blind).

        OPENING-RAMP GUARD (live run 20260819_044645, the 5.4 s reset freeze):
        contact_load is |eff|, and while the fingers DRIVE OPEN the effort
        spikes (measured -1.96 -> |1.96|) exactly as the width sweeps through
        the held band (0.041) — both gates passed and an EMPTY gripper (it had
        just settled at 0.001, the Gate-2 empty signature) read HELD, sending
        the reset into a place-back it could not finish. Nothing can be held
        while we are commanding open: after an open command, this returns
        False until the fingers have actually settled wide (>= 0.85)."""
        if self._opening:
            try:
                if float(np.asarray(obs[self.side]["gripper_pos"]).reshape(-1)[0]) >= 0.85:
                    self._opening = False      # settled open — guard done
            except Exception:
                pass
            return False
        try:
            return gripper_holding(obs, side=self.side)
        except Exception:
            return True

    def _open(self) -> None:
        """Command open AND arm the ramp guard (see _held_now)."""
        self._opening = True
        open_right_gripper()

    def act(self, obs: dict) -> dict:
        if self.failed:
            return hold()
        self.steps += 1
        if self.steps > self.MAX_STEPS:
            self.failed = True
            self.fail_reason = self.fail_reason or "step budget exceeded"
            return hold()

        if not self._valid_obs(obs):
            self.failed = True
            self.fail_reason = "malformed obs"
            return hold()

        ee = obs[self.side]["ee_pose"]
        table_z = table_height_z()
        xy = np.asarray(ee[4:6], dtype=float)
        z = float(ee[6])
        if self.confirmed_success and self.place_in_place and self.place_region is not None:
            # A human reward confirms the grasp, not that a late carry ended
            # above the table. Check every tick, including the release tick,
            # and stop rather than lowering into a bin or moving sideways.
            inside = (np.isfinite(xy).all() and any(
                x0 <= xy[0] <= x1 and y0 <= xy[1] <= y1
                for x0, x1, y0, y1 in self.place_region))
            if not inside:
                self.failed = True
                self.fail_reason = f"{self.side} in-place reset outside configured table region"
                return hold()

        self._tick_done(obs)          # done() is a PURE read; the streak ticks HERE
        if self.done(obs):
            return hold()

        if self._unrecoverable(obs):
            self.failed = True
            self.fail_reason = self.fail_reason or "lego lost / below table"
            return hold()

        if self._target_xy is None:
            if self.place_in_place:
                self._target_xy = (float(xy[0]), float(xy[1]))
            else:
                # area-weighted uniform over the L-shaped union
                areas = [(r[1] - r[0]) * (r[3] - r[2]) for r in self.PLACE_REGIONS]
                pick = self._rng.uniform(0.0, sum(areas))
                acc = 0.0
                rect = self.PLACE_REGIONS[-1]
                for r, a in zip(self.PLACE_REGIONS, areas):
                    acc += a
                    if pick <= acc:
                        rect = r
                        break
                x0, x1, y0, y1 = rect
                self._target_xy = (float(self._rng.uniform(x0, x1)),
                                   float(self._rng.uniform(y0, y1)))
        tx, ty = self._target_xy

        if self.phase == "check" and self.confirmed_success and self.place_in_place:
            # A human-confirmed hold can have an unusual width or weak effort.
            # Keep its existing grip and lower immediately; probing full close
            # or reclassifying it as empty can drop it from lift height.
            self.phase = "lower"

        if self.phase == "check":
            # CLEARLY-EMPTY SHORTCUT (user 2026-08-19: "Our RL is for a MIDDLE
            # sub-task: right-arm grasping" — every reset motion, even the
            # 0.5 s close/open probe, nudges pi0.5 toward its demo episode-
            # boundary states, whose learned behavior is "return to the
            # initial pose"). Fingers at width >= 0.60 cannot be holding
            # anything (long-axis holds cap ~0.55): skip the probe entirely —
            # ZERO gripper motion, done in ~2 ticks, pi0.5's mid-task flow
            # uninterrupted. Ambiguous widths still get the full-close probe.
            if self.noop_when_empty and not self.force_restage and self._check_ticks == 0:
                try:
                    w0 = float(np.asarray(obs[self.side]["gripper_pos"]).reshape(-1)[0])
                except Exception:
                    w0 = None
                if w0 is not None and w0 >= 0.60:
                    self.phase = "noop"

        if self.phase == "check":
            # ESTABLISH THE FULL-CLOSE ENVELOPE FIRST (review 2026-08-11,
            # critical): RESET is entered at the RL policy's PARTIAL close
            # (~0.20-0.26), exactly where gripper_holding is invalid — deciding
            # held-vs-empty on tick 1 dropped a held brick to "stage" (open at
            # lift height) whenever the ambiguous effort read < LOAD_HOLD.
            # Command full close and dwell ~0.5 s (close settles in ~0.3 s):
            # a held brick reaches the calibrated signature (width 0.009-0.011
            # or ~0.20 with eff 0.93-1.11); an empty gripper collapses to
            # <= 0.004, which the width gate rejects — then decide.
            self._check_ticks += 1
            if self._check_ticks <= 15:
                close_right_gripper()
                return hold()
            if self._held_now(obs):
                # EAP inverse: brick held (post-success) -> place it back.
                # place_in_place: lower at the CURRENT xy (no carry).
                if self.place_in_place:
                    self._target_xy = (float(xy[0]), float(xy[1]))
                    tx, ty = self._target_xy
                    self.phase = "lower"
                else:
                    self.phase = "carry"
            else:
                # Nothing held (cold boot / failed grasp with the brick still on
                # the table). noop_when_empty: reopen in place, done — see
                # __init__. Otherwise ESTABLISH the start state — open, rise;
                # done() verifies (open + retracted + brick visible via SAM3).
                # Brick truly gone -> _unrecoverable -> Call-Human.
                self.phase = ("noop" if (self.noop_when_empty and not self.force_restage)
                              else "stage")

        if self.phase == "noop":
            # Belt (same rule as stage): never open while full-close proprio —
            # decisive here — says HELD. Skipped right after our OWN in-place
            # release (the opening ramp sweeps the held band transiently).
            if not self._released_in_place and self._held_now(obs):
                if self.place_in_place:
                    self._target_xy = (float(xy[0]), float(xy[1]))
                    self.phase = "lower"
                else:
                    self.phase = "carry"
                return hold()       # locals tx,ty refresh next tick (we return here)
            grip = float(np.asarray(obs[self.side]["gripper_pos"]).reshape(-1)[0])
            if grip < 0.85:
                self._open()
                return hold()
            self._noop_done = True        # done() bypasses the raise band (see _tick_done)
            return hold()

        if self.phase == "stage":
            # BELT-AND-BRACES (review 2026-08-11): never open while proprio —
            # decisive under the reset's full-close command — says HELD. A
            # false image-lost alarm routed here would otherwise drop the brick
            # from carry height; route it back to the place-back instead.
            if self._held_now(obs):
                self.phase = "carry"
            else:
                grip = float(np.asarray(obs[self.side]["gripper_pos"]).reshape(-1)[0])
                if grip < 0.85:
                    self._open()
                    return hold()
                target_z = table_z + self.RAISE_Z_OFF
                if abs(z - target_z) > 0.012:
                    move_right_ee_to((float(xy[0]), float(xy[1]), float(target_z)), max_steps=60)
                    return hold()
                self.phase = "settle"
                return hold()

        if self.phase in ("carry", "lower") and not (self.confirmed_success and self.place_in_place):
            # Mid-carry drop detection, BOTH modalities: proprio full-close
            # collapse, or wrist+head+left views all explicitly losing the brick
            # for ~3 s. Either -> STAGE (open, rise, look); done()/_unrecoverable
            # then decide recoverable vs Call-Human.
            # DEBOUNCED proprio drop watch (2026-08-11): a single-tick not-held
            # reading (transient effort dropout on a long-axis hold) must not
            # open the gripper mid-carry — stage only after ~0.27 s sustained.
            if not self._held_now(obs):
                self._not_held_frames += 1
            else:
                self._not_held_frames = 0
            if self._not_held_frames >= self.NOT_HELD_FRAMES:
                self.phase = "stage"
            else:
                # IMAGE-LOST arm GATED ON THE HELD LANE (review 2026-08-11): the
                # sam3_lego DETECT lane structurally cannot see the held brick
                # (its 4% area cap rejects a near-lens brick), so in the
                # single-brick training scene "all views not-found" is the
                # NORMAL carry state, and the old unconditional 90-tick counter
                # opened the gripper mid-carry on every episode. Count only
                # while the wrist HELD lane (built for the near-lens view)
                # explicitly reports not-held; held True or no verdict -> the
                # full-close proprio held signature governs (decisive here).
                held_img = None
                try:
                    _hc = held_check
                except NameError:
                    _hc = None
                if _hc is not None:
                    try:
                        images = obs[self.wrist_camera]["images"]
                        rgb = images.get("rgb_hd", images["rgb"])
                        try:
                            r = _hc(rgb, cam=self.wrist_camera)
                        except TypeError:
                            # A camera-less adapter's default may be right;
                            # never send a left frame into that shared cache.
                            r = _hc(rgb) if self.side == "right" else None
                        held_img = None if r is None else bool(r.get("held"))
                    except Exception:
                        held_img = None
                if held_img is False:
                    missing, working = 0, 0
                    for cam in self._cameras:
                        r = self._detect(obs, cam)
                        if r is not None:
                            working += 1
                            if not r.get("found"):
                                missing += 1
                    if working > 0 and missing == working:
                        self._carry_lost_frames += 1
                    else:
                        self._carry_lost_frames = 0
                else:
                    self._carry_lost_frames = 0
                if self._carry_lost_frames >= 90:
                    self.phase = "stage"

        if self.phase == "carry":
            carry_z = table_z + self.CARRY_Z_OFF
            if abs(xy[0] - tx) > self.XY_TOL or abs(xy[1] - ty) > self.XY_TOL or z < carry_z - 0.01:
                # STALL ESCAPE (vial 21:59 lesson): no progress toward a
                # constrained target for ~1.5 s -> place HERE instead (the
                # current xy is above the table, reachable by construction).
                d = float(np.hypot(xy[0] - tx, xy[1] - ty)) + max(0.0, float(carry_z - z))
                if self._carry_last_d is not None and (self._carry_last_d - d) < 0.002:
                    self._carry_stall += 1
                else:
                    self._carry_stall = 0
                self._carry_last_d = d
                if self._carry_stall >= 45:
                    self._target_xy = (float(xy[0]), float(xy[1]))
                    tx, ty = self._target_xy
                    self.phase = "lower"
                else:
                    move_right_ee_to((tx, ty, float(carry_z)), max_steps=60)
                    return hold()
            else:
                self.phase = "lower"

        if self.phase == "lower":
            # Release WAYPOINT = the LIVE grasp z of THIS episode's pick (the
            # verifier's close-attempt edge), clamped by the contamination rail;
            # fallback = table_z + LOWER_Z_OFF.
            if self.place_z is not None and np.isfinite(self.place_z):
                pz = min(float(self.place_z), table_z + self.PLACE_Z_BAND)
                target_z = max(pz, table_z + 0.008)
            else:
                target_z = table_z + self.LOWER_Z_OFF
            try:
                wrist_err = float(tilt_error())
            except NameError:
                try:
                    wrist_err = float(ori_error())
                except NameError:
                    wrist_err = 0.0
            # UNTWIST WITH HYSTERESIS, HOLDING ALTITUDE (live run 2026-08-11
            # 21:16 reset #3): the old gate commanded z back UP to table_z+0.10
            # on every tilt blip over 0.12 — but the DLS couples position and
            # orientation, so each descent step nudged the tilt over threshold
            # and the arm PUMPED 0.13<->0.18 m at ~1 Hz for 700+ ticks without
            # ever releasing (the "not smooth" behavior). Now: pause the
            # descent AT THE CURRENT height (never dive, never jump up) while
            # the orientation task corrects; resume below TILT_LOW. A brick at
            # the fin tips tolerates small tilt above ~2 cm, unlike a vial.
            # BOUNDED (live run 20260819_044645): an untwist that never
            # converges froze the descent for 5.4 s (identical commands) until
            # the agent escalated. After ~1.5 s of pausing, descend anyway — a
            # brick between the fins tolerates the residual tilt.
            self._untwist_ticks = getattr(self, "_untwist_ticks", 0)
            if (wrist_err > 0.16 or (self._untwisting and wrist_err > 0.08)) \
                    and self._untwist_ticks < 45:
                self._untwist_ticks += 1
                self._untwisting = True
                self._lower_stall = 0
                self._lower_last_z = None
                move_right_ee_to((tx, ty, float(max(z, table_z + 0.03))), max_steps=60)
                return hold()
            self._untwisting = False
            # PROPRIO CONTACT: a stalled descent near the target = the held
            # brick is pressing the table -> release point reached. A stall HIGH
            # UP is a kinematic wedge — retarget once to the current xy, never
            # release there.
            if self._lower_last_z is not None and (self._lower_last_z - z) < 0.0005:
                self._lower_stall += 1
            else:
                self._lower_stall = 0
            stalled = self._lower_stall >= 15          # ~0.5 s of no downward progress
            self._lower_last_z = z
            contact = stalled and z <= target_z + 0.05
            if stalled and not contact and not self._lower_retargeted:
                self._lower_retargeted = True
                self._target_xy = (float(xy[0]), float(xy[1]))
                tx, ty = self._target_xy
                self._lower_stall = 0
            reached = z <= target_z + 0.008
            if not (reached or contact):
                # GENTLE DESCENT: incremental targets just ahead of the observed
                # z keep the command integrator from winding into the table.
                step_down = 0.010 if z <= target_z + 0.04 else 0.012
                move_right_ee_to((tx, ty, float(max(float(target_z), z - step_down))),
                                 max_steps=60)
                return hold()
            self.phase = "open"        # PROPRIO RELEASE: reached/contact = brick at the table

        if self.phase == "open":
            self._open()
            self.release_steps += 1
            if self.release_steps >= 2:
                if self.place_in_place:
                    # done in place via the noop path — no raise (user
                    # 2026-08-19: the reset just lowers and releases)
                    self._released_in_place = True
                    self.phase = "noop"
                else:
                    self.phase = "raise"
            return hold()

        if self.phase == "raise":
            target_z = table_z + self.RAISE_Z_OFF
            if z < target_z - 0.008:
                move_right_ee_to((tx, ty, float(target_z)), max_steps=60)
                return hold()
            self.phase = "settle"

        return hold()

    def _tick_done(self, obs: dict) -> None:
        """Advance the done-debounce streak — called EXACTLY ONCE per control
        tick from act() (2026-08-11: the old side-effecting done() was called
        both by act() and by the agent each tick, silently halving the
        2-consecutive-tick debounce to 1)."""
        # Height and open fingers alone do not establish completion: while the
        # full-close probe is still moving, two open observations used to end it.
        if self.phase != "settle" and not (self.phase == "noop" and self._noop_done):
            self._done_streak = 0
            return
        try:
            table_z = table_height_z()
            ee = obs[self.side]["ee_pose"]
            grip = float(np.asarray(obs[self.side]["gripper_pos"]).reshape(-1)[0])
            holding = gripper_holding(obs, side=self.side)
        except Exception:
            self._done_streak = 0
            return
        z = float(ee[6])
        # Human training must finish opening before the next VLA approach can
        # close again. The target remains 1.0; feedback need not equal it exactly.
        open_enough = grip >= .95 if self.confirmed_success else grip > .85
        # Band anchored to the RAISE target: the retract must actually have
        # happened so RL starts ABOVE the approach window with a clear wrist view.
        above_table = table_z + self.RAISE_Z_OFF - 0.015 <= z <= table_z + self.DONE_Z_CAP
        # noop fast path: no raise happened by design — the empty-verified
        # reopen IS the finished state (phase-gated: success restages still
        # must satisfy the real band).
        if self._noop_done and self.phase == "noop":
            above_table = True
        # SINGLE-ATTEMPT semantics, PROPRIO-only (vial rule): released +
        # retracted = finished; the RL-entry gate re-verifies the scene (brick
        # visible) before every RL start anyway.
        if open_enough and above_table and not holding:
            self._done_streak += 1
        else:
            self._done_streak = 0

    def done(self, obs: dict) -> bool:
        """PURE predicate — no state advance (see _tick_done). Any caller may
        probe it any number of times per tick."""
        if self.failed or not self._valid_obs(obs):
            return False
        return self._done_streak >= 2

    @property
    def empty_retry(self) -> bool:
        """Only an empty retry may resume the pre-reset VLA chunk.

        In-place placement also finishes in the low-height noop phase, but it
        changes the scene: the next grasp needs verification and a fresh plan.
        """
        return self._noop_done and not self._released_in_place

    def _valid_obs(self, obs: dict) -> bool:
        try:
            arm = obs[self.side]
            _ = obs[self.other_side]
            ee = np.asarray(arm["ee_pose"], dtype=float)
            grip = np.asarray(arm["gripper_pos"], dtype=float)
            joint_pos = np.asarray(arm["joint_pos"], dtype=float)
            joint_vel = np.asarray(arm["joint_vel"], dtype=float)
            joint_eff = np.asarray(arm["joint_eff"], dtype=float)
            images = obs[self.wrist_camera]["images"]
            img = images.get("rgb_hd", images["rgb"])
            _ = obs["head_camera"]["images"]["rgb"]
            _ = obs[self.other_wrist_camera]["images"]["rgb"]
        except Exception:
            return False
        # i2rt returns joint_vel/joint_eff UNSLICED (7, incl. gripper motor)
        return (
            ee.shape == (7,)
            and grip.size >= 1
            and joint_pos.size >= 6
            and joint_vel.size >= 6
            and joint_eff.size >= 6
            # Keep invalid sensor values out of motion even with no XY gate.
            and all(np.isfinite(value).all() for value in (ee, grip, joint_pos, joint_vel, joint_eff))
            and hasattr(img, "shape")
            and len(img.shape) == 3
            and img.shape[2] == 3
        )

    def _unrecoverable(self, obs: dict) -> bool:
        """Brick truly gone (all working views not-found, own wrist among them,
        sustained ~3 s, while not holding) or the EE below the table. Detector
        semantics: dict with found=False = worked-and-empty; None = lane
        unavailable (never counts as lost)."""
        def _vis(r):
            return r is not None and bool(r.get("found"))
        try:
            table_z = table_height_z()
            z_now = float(obs[self.side]["ee_pose"][6])
            if self.confirmed_success and self.place_in_place:
                # The confirmed-success path still obeys the table safety
                # floor, valid observations, step budget and release waypoint.
                # Image/effort held diagnoses do not override that success.
                return bool(z_now < table_z - 0.03)
            results = [self._detect(obs, cam) for cam in self._cameras]
            grip = float(np.asarray(obs[self.side]["gripper_pos"]).reshape(-1)[0])
            holding = gripper_holding(obs, side=self.side)
        except Exception:
            return False
        working = [r for r in results if r is not None]
        wrist_r = results[0] if results else None
        lost_now = ((not holding) and len(working) >= 2 and wrist_r is not None
                    and not any(_vis(r) for r in working))
        self._unrec_lost = self._unrec_lost + 1 if lost_now else 0
        lego_lost = self._unrec_lost >= 90
        below_table = z_now < table_z - 0.03
        # empty-closed: SUSTAINED + 2-view corroborated (2026-08-11) — the
        # check phase manufactures a transient full-close-empty on every
        # failed-episode entry; see EMPTY_CLOSED_FRAMES.
        empty_now = (grip < 0.004 and not holding and len(working) >= 2
                     and wrist_r is not None and not any(_vis(r) for r in working))
        self._unrec_empty = self._unrec_empty + 1 if empty_now else 0
        empty_closed = self._unrec_empty >= self.EMPTY_CLOSED_FRAMES
        return bool(below_table or lego_lost or empty_closed)
