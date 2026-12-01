class LegoGraspVerifiers:
    """Reward verifier for the right-arm LEGO grasp + 1 s stable-lift sub-task
    (YAM-abc, FlexPoint gripper, SAM3 perception).

    IMAGE-PRIMARY success — the reverse of the vial verifier's proprio-only rule,
    forced by hardware: the pi0.5 policy closes the FlexPoint to ~0.20-0.26
    (partial), where measured width AND gripper effort track the command with or
    without a brick (eval 222505, montage_222505_rwrist_hold.png). Proprio owns
    the TIMING (closed-ish + lifted, 30 Hz precise); the wrist camera's SAM3
    held-check (brick between the fingertips) is the success authority.

    Verdict dict keys follow the agent's hardcoded protocol: start_ok / success /
    unrecoverable / reason / vial_visible / vial_standing / vial_fallen — the
    vial_* names mean "lego" here. Bricks cannot fall over: vial_fallen is
    always False and vial_standing is True whenever a brick is found.
    """

    # Gripper WIDTH thresholds — OBSERVATION units [0,1] (FlexPoint, open=1).
    # Demo-calibrated (225004 eps 0000/0002/0003 + eval 215549/222505):
    #   open plateau 0.999; policy partial close 0.20-0.26; full close on a
    #   2x4 brick 0.0089-0.0105; empty full close collapses toward ~0.00.
    OPEN_WIDTH = 0.90
    EMPTY_WIDTH = 0.004              # below = collapsed EMPTY full close
    CLOSE_ATTEMPT_WIDTH = 0.50       # below = closing/closed (attempt marker)
    CLOSED_ISH_WIDTH = 0.55          # success gate: gripper is not open
    # Below-table margin: the table plane varies ~11 mm across episodes and the
    # eval policy grazes to table_z-0.017 during legitimate misses (222505
    # t=1614, z 0.1133 ON the table) — 0.015 false-escalated in offline replay.
    # 0.030 matches the reset's unrecoverable margin; a real strike jams far lower.
    TABLE_MARGIN_M = 0.030

    # Full-close effort gate (reset-context checks only — NOT a success signal
    # at partial close): holding 0.93-1.11, free -0.08 (demos).
    LOAD_HOLD = 0.35
    LOAD_LOW = 0.10
    # STRONG-hold effort floor for explicit proprio-only diagnostics (found
    # 2026-08-22 when the width-history fix un-masked it on eval 222505
    # t=1520-1530: an EMPTY mid-air squeeze sits SETTLED at width 0.062-0.065
    # with |eff| 0.40-0.67 — above LOAD_HOLD — for 10+ ticks). Genuine holds
    # measure 0.93-1.11 (Gate 2), so 0.80 splits the bands with ~0.13 margin
    # each way. The reset's carry checks keep LOAD_HOLD: they run under the
    # full-close COMMAND where 0.35 is calibrated and width corroborates.
    STRONG_LOAD = 0.80

    def __init__(self, side: str = "right", stable_frames: int = 30, lift_m: float = 0.05,
                 lost_frames: int = 90, fallen_frames: int = 90,
                 success_image_confirm: bool = True, fallen_terminates: bool = False,
                 grasp_z_band_m: float = 0.04, held_wait_ticks: int = 90,
                 wreck_frames: int = 45,
                 viewing_region: tuple = (0.16, 0.47, -0.22, 0.31),
                 reopen_width: float = 0.60, stable_hold_s: float = 1.0,
                 held_sample_max_age_s: float = 1.5, human_reward_only: bool = False):
        # Keep legacy frame settings readable for old callers. They no longer
        # determine success; stable_hold_s and source-frame time do.
        self.side = str(side)
        self.stable_frames = max(1, int(stable_frames))
        self.stable_hits = max(1, self.stable_frames - 3)
        # A tick count is not elapsed time: 17/20 votes previously rewarded
        # an empty lift after only 0.62 s. Image samples must now bracket a
        # full second AFTER the fresh table grasp reaches the lift boundary.
        self.stable_hold_s = float(stable_hold_s)
        self.held_sample_max_age_s = float(held_sample_max_age_s)
        if not np.isfinite(self.stable_hold_s) or self.stable_hold_s < 1.0:
            raise ValueError("stable_hold_s must be at least 1.0 second")
        if not np.isfinite(self.held_sample_max_age_s) or self.held_sample_max_age_s <= 0:
            raise ValueError("held_sample_max_age_s must be positive")
        self._clear_stable_hold()
        self.lift_m = max(0.0, float(lift_m))
        self.lost_frames = max(1, int(lost_frames))
        self.fallen_frames = max(1, int(fallen_frames))      # kept for ctor compat; unused
        self.success_image_confirm = bool(success_image_confirm)
        self.human_reward_only = bool(human_reward_only)
        self.fallen_terminates = bool(fallen_terminates)     # bricks: no fallen rule
        # last_grasp_z capture band: close-attempt edges above table_z + this are
        # mid-lift re-closes, not table grasps (demo closes: table_z + 0.003..0.009).
        # 0.04 (review 2026-08-11): the old 0.10 band CONTAINED the lift zone
        # (grasp_z + lift_m ~= table_z + 0.055) — a width flicker across 0.5
        # mid-lift re-latched grasp_z upward, draining the success window and
        # contaminating the reset's place_z. 0.04 clears the demo closes with
        # 4x margin and excludes every lifted pose.
        self.grasp_z_band_m = float(grasp_z_band_m)
        # The frozen LEGO policy reopens only to ~0.60-0.80 between attempts
        # (20260907_160642). A full-open 0.85 gate missed every close in that
        # recording. Hysteresis separates a deliberate reopening from width
        # jitter around CLOSE_ATTEMPT_WIDTH; it is an attempt marker, not held
        # evidence. Human-label training also sees partial reopens ~0.50-0.53
        # (213823); its configured threshold only controls attempt/hold timing.
        # Automatic reward retains hysteresis above CLOSE_ATTEMPT_WIDTH.
        self.reopen_width = float(reopen_width)
        reopen_floor = 0.0 if self.human_reward_only else self.CLOSE_ATTEMPT_WIDTH
        if not reopen_floor < self.reopen_width <= 1.0:
            raise ValueError("reopen_width must be positive and at most 1.0; "
                             "automatic reward requires it above close width")
        # SAM3-OUTAGE ESCALATION threshold (user rule 2026-08-11: images are
        # ALWAYS required to confirm success and switch phases — gripper width
        # varies with the lego's shape, so proprio can never stand in; if SAM3
        # is not available, CALL HUMAN). A held lane silent this many ticks
        # (~3 s) while the proprio timing gates hold, or the detect lanes dead
        # for detect_outage_ticks, marks the episode UNRECOVERABLE -> the agent
        # freezes and calls the human. Never a proprio fallback.
        self.held_wait_ticks = max(1, int(held_wait_ticks))
        self.detect_outage_ticks = 300     # ~10 s of ALL detect lanes dead
        # A cached detect verdict older than this counts as a DEAD lane (verify
        # pass 2026-08-11: the perception caches are never invalidated, so a
        # mid-session SAM3 death left every lane serving its pre-outage verdict
        # forever and the outage watch was boot-only). 15 s > the slowest
        # configured lane throttle (8 s) + latency; verdicts without a t_mono
        # stamp (legacy backends, stubs) count as fresh.
        self.detect_stale_s = 15.0
        # grasp_wrecked debounce (2026-08-11): the reset's check phase full-
        # closes an EMPTY gripper on every failed-episode entry — a single-tick
        # wreck verdict escalated restageable scenes; ~1.5 s of sustained
        # collapsed+missing is required now (the stage phase reopens within
        # ~0.7 s on the legit path, so it can never accumulate).
        self.wreck_frames = max(1, int(wreck_frames))
        # Where "brick not found" counts as evidence (EE overlooking the table)
        # — the user-traced right-table envelope MINUS the bin column (x capped
        # at 0.47, live run 2026-08-11: bin-facing poses see only containers, so
        # not-found there is not loss evidence). Ctor-configurable.
        # Human left training also includes the positive-Y pickup observed in
        # 220531. Keep disjoint observed patches separate rather than treating
        # the unobserved gap between them as calibrated table coverage.
        try:
            regions = np.asarray(viewing_region, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("viewing_region must be a finite rectangle or union of rectangles") from exc
        single_region = regions.shape == (4,)
        if single_region:
            regions = regions.reshape(1, 4)
        if (regions.ndim != 2 or regions.shape[1] != 4 or not len(regions)
                or not np.isfinite(regions).all()
                or np.any(regions[:, 0] >= regions[:, 1])
                or np.any(regions[:, 2] >= regions[:, 3])):
            raise ValueError("viewing_region must contain finite (x0,x1,y0,y1) rectangles with increasing bounds")
        self._viewing_regions = tuple(tuple(float(v) for v in rect) for rect in regions)
        self.viewing_region = self._viewing_regions[0] if single_region else self._viewing_regions

        self._ok_window: list = []
        self._close_attempted = False
        self._table_grasp_attempted = False
        self._was_closing = False
        self._grasp_reopen_armed = False
        self._lost_count = 0
        self._wreck_count = 0
        self._held_wait = 0
        self._held_true_ids: set = set()
        self._held_tick = 0
        self._percep_silent = 0
        # Per-episode epoch for the held-verdict cache (bumped in _reset(), which
        # the agent calls at every episode end / attempt boundary): a held=True
        # cached while the reset/VLA carries the PREVIOUS episode's brick can
        # never be read by the next episode's empty close+lift. In the eval
        # loop the grasp skill fires several times per episode (several legos) —
        # the epoch isolates every attempt, not just training episodes.
        self._epoch = 0
        # link_6 z at the close-attempt RISING EDGE (width first crossing below
        # CLOSE_ATTEMPT_WIDTH at table height) = the height the brick was picked
        # from. The agent plumbs this into the reset as place_z. Proprio width
        # cannot confirm the hold at partial close, so the EDGE OF CLOSING is
        # the capture moment — not a "holding" rising edge as with vials.
        self.last_grasp_z = None

    # -- vision cues (SAM3 detect lane; wrist-primary cascade) ----------------
    def _consult_order(self):
        w = f"{self.side}_wrist_camera"
        o = "left_wrist_camera" if self.side == "right" else "right_wrist_camera"
        return (w, "head_camera", o)

    def _detect(self, obs, cam):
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

    def _probe_lanes(self, obs):
        """(missing, any_worked): missing iff >=2 views WORKED, all say
        not-found, and the own-wrist camera is among them (camera rule
        2026-08-10: right wrist primary; head and left wrist corroborate).
        any_worked False = every detect lane returned None — the perception
        outage signal (user rule 2026-08-11: no images, no loop -> Call-Human)."""
        import time as _time
        now = _time.monotonic()
        worked = []
        found = False
        for cam in self._consult_order():
            r = self._detect(obs, cam)
            if r is None:
                continue
            t = r.get("t_mono")
            if t is not None and (now - float(t)) > self.detect_stale_s:
                continue                     # pre-outage verdict = dead lane
            worked.append(cam)
            if r.get("found"):
                found = True
        missing = (not found and len(worked) >= 2
                   and f"{self.side}_wrist_camera" in worked)
        return missing, bool(worked)

    def _held_lane_exists(self) -> bool:
        try:
            return held_check is not None
        except NameError:
            return False

    def _held_raw(self, obs):
        """EPOCH-KEYED wrist-camera SAM3 held verdict DICT (or None). The
        per-episode cache key makes a previous episode's carry-time held=True
        structurally unreadable here (a wall-clock stamp was defeated by
        worker-dequeue timing). The raw dict is returned so the success rule
        can count DISTINCT verdict objects (two independent image samples)."""
        if not self._held_lane_exists():
            return None
        try:
            cam = f"{self.side}_wrist_camera"
            imgs = obs[cam]["images"]
            key = "rgb_hd" if "rgb_hd" in imgs else "rgb"
            rgb = imgs[key]
            frame_time = imgs.get(key + "_time")
            calls = [dict(cam=cam, epoch=self._epoch, frame_time=frame_time),
                     dict(cam=cam, epoch=self._epoch), dict(cam=cam)]
            if self.side == "right":
                # Camera-less historical adapters default to right. Preserve
                # those callers without sending left frames into a right cache.
                calls += [dict(epoch=self._epoch, frame_time=frame_time),
                          dict(epoch=self._epoch), {}]
            for kwargs in calls:
                try:
                    return held_check(rgb, **kwargs)
                except TypeError:
                    continue
            return None
        except Exception:
            return None

    # -- protocol -------------------------------------------------------------
    # WIDTH-SETTLED GUARD (live run 20260819_044645): contact_load is |eff|, so
    # while the fingers DRIVE (opening or closing ramp) the effort spikes
    # (measured |1.96|) exactly as the width sweeps through the held band — an
    # EMPTY gripper then satisfies the held signature for ~0.3 s. A real hold is
    # STATIC: require the width to have settled (spread <= 0.02 over ~4 ticks)
    # before it can count toward the reward. The success window needs the brick
    # lifted 5 cm anyway, which is long after the close settles, so no genuine
    # grasp is lost.
    def _track_width(self, width: float, span: int = 4) -> None:
        h = getattr(self, "_w_hist", None)
        if h is None:
            h = self._w_hist = []
        h.append(float(width))
        if len(h) > span:
            del h[:-span]

    def _width_settled(self, span: int = 4, tol: float = 0.02) -> bool:
        # PURE READ (2026-08-22 re-review): the old combined update-and-test
        # only ran on closing+lifted ticks (short-circuit), so the history went
        # STALE between attempts and a new close's first ticks could read
        # "settled" against last attempt's leftover widths — reopening the
        # ramp-phantom window this guard exists to close. _track_width now runs
        # UNCONDITIONALLY every evaluate() tick.
        h = getattr(self, "_w_hist", None) or []
        return len(h) == span and (max(h) - min(h)) <= tol

    def _clear_stable_hold(self):
        self._lift_stable_since = None
        self._positive_capture_first = None
        self._positive_capture_last = None
        self._last_hold_capture = None

    def _stable_hold_verdict(self, now, physical_ok, strong_proprio, held_raw):
        """Elapsed, continuous lift plus fresh images spanning the hold interval.

        Cached rereads, pre-lift images and inference completion timestamps do
        not extend evidence. Proprio can reject an empty/released gripper but
        cannot replace the camera when image confirmation is configured.
        """
        result = dict(success=False, grasp_held=None, grasp_held_sample_time=None,
                      grasp_stable_elapsed_s=0.0, grasp_stable_required_s=self.stable_hold_s)
        if not physical_ok:
            self._clear_stable_hold()
            return result
        if self._lift_stable_since is None:
            self._lift_stable_since = now

        if not self.success_image_confirm:
            # Explicit proprio-only operation (offline diagnostics). It still
            # requires an uninterrupted real second of the strong signature.
            if not strong_proprio:
                self._lift_stable_since = None
                return result
            elapsed = now - self._lift_stable_since
            result.update(grasp_stable_elapsed_s=elapsed,
                          success=elapsed >= self.stable_hold_s)
            return result

        capture = None
        if isinstance(held_raw, dict) and isinstance(held_raw.get("held"), (bool, np.bool_)):
            try:
                stamp = float(held_raw["t_capture"])
                if np.isfinite(stamp) and 0.0 <= now - stamp <= self.held_sample_max_age_s:
                    capture = stamp
            except (KeyError, TypeError, ValueError):
                pass
        if capture is None:
            self._positive_capture_first = self._positive_capture_last = None
            return result
        if capture < self._lift_stable_since:
            return result  # a table brick before lifting is not a held brick
        if self._last_hold_capture is not None and capture < self._last_hold_capture:
            return result  # late/out-of-order frames cannot reverse newer evidence
        fresh = capture != self._last_hold_capture
        self._last_hold_capture = capture
        held = bool(held_raw["held"])
        result.update(grasp_held=held, grasp_held_sample_time=capture)
        if not held:
            self._positive_capture_first = self._positive_capture_last = None
            return result
        if fresh:
            last = self._positive_capture_last
            if last is None or capture - last > self.held_sample_max_age_s:
                self._positive_capture_first = capture
            self._positive_capture_last = capture
        first, last = self._positive_capture_first, self._positive_capture_last
        if first is not None and last is not None:
            elapsed = last - first
            result.update(grasp_stable_elapsed_s=elapsed,
                          success=(elapsed >= self.stable_hold_s
                                   and now - self._lift_stable_since >= self.stable_hold_s))
        return result

    def evaluate(self, obs: dict, *, geometry_only: bool = False) -> dict:
        # The inactive arm's human-training ownership watch needs fresh
        # table-close history, without issuing vision work or advancing its
        # perception-outage counters. This path never supplies a reward.
        if geometry_only and not self.human_reward_only:
            raise ValueError("geometry_only is limited to human-reward ownership tracking")
        import time
        now = time.monotonic()
        result = {"start_ok": False, "success": False, "unrecoverable": False, "reason": "",
                  "vial_visible": True,      # fail-open: detector-down must not block resume
                  "vial_fallen": False,      # bricks cannot fall over
                  "vial_standing": True}     # a found brick is always a valid target

        try:
            width = gripper_width(obs, side=self.side)
            load = contact_load(obs, side=self.side)
            z = ee_z(obs, side=self.side)
            table_z = table_height_z()
            ee = np.asarray(obs[self.side]["ee_pose"], dtype=float).reshape(-1)
        except Exception:
            self._clear_stable_hold()
            return result      # keep the attempt/epoch, but a gap breaks stable-hold evidence

        if not (np.isfinite(width) and np.isfinite(z) and np.isfinite(table_z)):
            self._clear_stable_hold()
            return result

        below_table = z < table_z - self.TABLE_MARGIN_M
        self._track_width(width)         # every tick — _width_settled is a pure read
        result["start_ok"] = (width >= self.OPEN_WIDTH) and not below_table

        closing = width <= self.CLOSE_ATTEMPT_WIDTH
        if closing:
            self._close_attempted = True

        # Arm on this attempt's observed reopening and consume it on the next
        # closing edge. An approach may take longer than 30 ticks; elapsed
        # descent must not erase the evidence that the fingers reopened. A
        # close above the table band consumes the arm without creating a
        # table-grasp marker, so descending already closed cannot fake a pick.
        if width >= self.reopen_width:
            self._grasp_reopen_armed = True
            self._table_grasp_attempted = False
        if closing and not self._was_closing:
            if self._grasp_reopen_armed and not below_table \
                    and z <= table_z + self.grasp_z_band_m:
                self.last_grasp_z = z
                self._table_grasp_attempted = True
            self._grasp_reopen_armed = False
        self._was_closing = closing

        # In human-label training this marker ONLY stops motion for review.
        # A close that started above the narrow table band, or a wider partial
        # close, must not let the full-task policy carry into a container.
        # Track its lowest observed table height for the eventual place-back.
        # Automatic reward mode keeps its stricter reopening/close-edge rule.
        if (self.human_reward_only and width < self.reopen_width and not below_table
                and z <= table_z + self.grasp_z_band_m):
            self.last_grasp_z = (min(z, self.last_grasp_z)
                                 if self._table_grasp_attempted and self.last_grasp_z is not None else z)
            self._table_grasp_attempted = True

        lift_base = self.last_grasp_z if self.last_grasp_z is not None else table_z + 0.007
        lifted = z >= lift_base + self.lift_m
        # Training may hold here while the existing reward checks mature,
        # preventing the frozen full-task policy from carrying to a drawer.
        candidate_closed = width < self.reopen_width if self.human_reward_only else closing
        result["grasp_table_attempted"] = bool(self._table_grasp_attempted and candidate_closed)
        result["grasp_lift_candidate"] = bool(self._table_grasp_attempted and candidate_closed
                                             and lifted and not below_table)
        result["grasp_lift_ready"] = bool(result["grasp_lift_candidate"]
                                         and width > self.EMPTY_WIDTH)
        if geometry_only:
            return result

        # ISSUE the wrist held lane from the FIRST CLOSING tick (live run
        # 2026-08-11 21:05: pi0.5 grasps, lifts, and DROPS INTO THE BIN in
        # ~3 s total — waiting for closing+lifted before the first issue left
        # only ~0.5 s of confirmed hold and success never fired, so the loop
        # missed a genuine grasp and pi0.5 finished the whole task). The
        # close->lift gap (~0.5 s) now pre-pays the throttle+SAM3 latency.
        r_held = None
        if closing and self.success_image_confirm and not self.human_reward_only:
            r_held = self._held_raw(obs)   # image mode only — don't spend SAM3
                                           # budget when gripper state judges
        physical_ok = result["grasp_lift_ready"]
        strong_proprio = (physical_ok and self._width_settled()
                          and load >= self.STRONG_LOAD
                          and gripper_holding(obs, side=self.side))
        if not self.human_reward_only:
            result.update(self._stable_hold_verdict(now, physical_ok, strong_proprio, r_held))
        else:
            # Geometry stops the full-task carry, but it does not judge the
            # grasp. The human observes the LEGO and supplies the reward.
            result.update(grasp_held=None, grasp_held_sample_time=None,
                          grasp_stable_elapsed_s=None, grasp_stable_required_s=self.stable_hold_s)
        # A stale/missing held result cannot stand in for a successful grasp.
        # Retain the existing perception-outage escalation as well as the
        # agent's bounded verification wait and 20-second attempt deadline.
        if (not self.human_reward_only and physical_ok and self.success_image_confirm
                and result["grasp_held"] is None):
            self._held_wait += 1
        else:
            self._held_wait = 0
        held_lane_down = self._held_wait >= self.held_wait_ticks

        # -- degrading-failure taxonomy (RoboClaw) -> Call-Human ------------------
        missing, any_lane_worked = self._probe_lanes(obs)
        result["vial_visible"] = not missing
        # PERCEPTION OUTAGE watch (user rule 2026-08-11): every detect lane dead
        # for ~10 s while a held lane is configured (i.e. a live deployment, not
        # the offline harness) -> the loop may not run or switch phases without
        # images -> Call-Human.
        if self._held_lane_exists():
            self._percep_silent = 0 if any_lane_worked else self._percep_silent + 1
        percep_down = (self._held_lane_exists()
                       and self._percep_silent >= self.detect_outage_ticks)

        # lego lost: sustained explicit not-found while NOT plausibly holding and
        # only while the wrist actually overlooks the table region (vial lesson:
        # counting "not found" while the arm roams elsewhere false-escalates).
        load_known = load >= 0.0
        maybe_holding = closing and (not load_known or load >= self.LOAD_LOW or width > self.EMPTY_WIDTH)
        try:
            x, y = float(ee[4]), float(ee[5])
            viewing = (z <= table_z + 0.20
                       and np.isfinite([x, y]).all()
                       and any(vx0 <= x <= vx1 and vy0 <= y <= vy1
                               for vx0, vx1, vy0, vy1 in self._viewing_regions))
        except Exception:
            viewing = False
        if (not missing) or maybe_holding or result["success"]:
            self._lost_count = 0
        elif viewing:
            self._lost_count += 1
        # lost requires a CLOSE ATTEMPT first (live run 2026-08-11 20:55: pi0.5's
        # normal full-task wandering kept the staged brick out of the wrist view
        # for >3 s and lego_lost false-escalated 6 s into the FIRST episode,
        # before any grasp — same construction as the vial fallen rule: before
        # the policy has closed on anything, "not visible" only means the
        # approach hasn't found it yet; the 60 s approach timeout owns that).
        lego_lost = self._lost_count >= self.lost_frames and self._close_attempted

        # closed-empty wreck: a FULL collapse (only the reset/agent command full
        # close; the policy's partial close never reaches EMPTY_WIDTH) with the
        # brick also gone -> the scene left the recoverable envelope. SUSTAINED
        # ~1.5 s (2026-08-11): the reset's check phase creates exactly this
        # signature for ~0.5-0.7 s on every failed-episode entry before its
        # stage phase reopens — a single-tick verdict escalated restageable
        # scenes to Call-Human; a real wreck (brick truly gone) accumulates
        # trivially past the debounce.
        empty_collapsed = width <= self.EMPTY_WIDTH
        no_contact = (not load_known) or load <= self.LOAD_LOW
        wreck_now = (self._close_attempted and empty_collapsed and no_contact
                     and z < table_z + self.lift_m and missing)
        self._wreck_count = self._wreck_count + 1 if wreck_now else 0
        grasp_wrecked = self._wreck_count >= self.wreck_frames

        result["unrecoverable"] = bool(below_table or lego_lost or grasp_wrecked
                                       or held_lane_down or percep_down)
        # Exported for the agent's HUMAN policy (2026-08-11): a PERCEPTION
        # outage must hold the human phase indefinitely (never run blind — user
        # rule), while scene causes may time out into the periodic RESET
        # re-check (user rule: the human restages within 10 s).
        result["percep_down"] = bool(held_lane_down or percep_down)

        if result["start_ok"]:
            self._close_attempted = False

        if result["unrecoverable"]:
            result["success"] = False
            self._clear_stable_hold()
            self._ok_window = []
            if below_table:
                result["reason"] = ("gripper went below the table surface — check the arm "
                                    "and restage a lego in the right-table pickup region")
            elif held_lane_down or percep_down:
                result["reason"] = ("SAM3 perception UNAVAILABLE (held/detect lanes silent) "
                                    "— image confirmation is mandatory for this task; "
                                    "check the SAM3 server on :8114, then restage")
            elif lego_lost:
                result["reason"] = ("lego no longer visible in wrist+head cameras (likely "
                                    "knocked off the table or into a bin) — place a lego "
                                    "on the right table")
            else:
                result["reason"] = ("grasp failed: gripper collapsed empty and the lego is "
                                    "gone — restage a lego in the right-table pickup region")

        return result

    def begin_attempt(self, obs):
        """Start a clean attempt, retaining only its current observed reopening.

        The selector fires while the gripper is open, then the frozen chunk
        can close on the very next tick. Resetting without seeding this entry
        observation would lose the only reopening sample. No prior grasp,
        lifted hold, left-arm state, or held-image cache crosses the boundary.
        """
        self._reset()
        try:
            width = gripper_width(obs, side=self.side)
        except Exception:
            return
        if np.isfinite(width):
            self._grasp_reopen_armed = bool(width >= self.reopen_width)
            self._was_closing = bool(width <= self.CLOSE_ATTEMPT_WIDTH)
            self._track_width(width)

    def _reset(self):
        self._clear_stable_hold()
        self._ok_window = []
        self._close_attempted = False
        self._table_grasp_attempted = False
        self._was_closing = False
        self._grasp_reopen_armed = False
        self._lost_count = 0
        self._wreck_count = 0
        self._held_wait = 0
        self._held_true_ids = set()
        self._held_tick = 0
        self._w_hist = []                # width history: never crosses attempts
        # _percep_silent is NOT zeroed here (verify pass 2026-08-11): it is a
        # PROCESS-health watch, not per-episode state — per-attempt zeroing at
        # eval's ~3.5 s cadence would defer the outage escalation forever.
        # New episode/attempt: bump the held-cache epoch — the previous
        # episode's verdicts (incl. any cached during its reset/VLA carry)
        # become unreadable. last_grasp_z is deliberately KEPT: the agent
        # consumes it exactly once into the reset's place_z at RESET entry
        # (which happens AFTER this call) and then clears it.
        self._epoch += 1
