class LegoGraspSelector:
    """Policy SELECTOR for the right-arm lego grasp on YAM-abc — image-grounded.

      VLA -> 'rl'  when the open gripper has descended into the grasp band and
                   the wrist camera's SAM3 lane sees a
                   lego near the image CENTER (the wrist looks out between the
                   fingers, so centered = gripper above it) — for start_frames
                   consecutive ticks.
                   `enforce_region` additionally gates XY for legacy configs;
                   dual training and evaluation disable it on both arms.
      RL  -> 'vla' (inference profile) after a sustained held+lifted streak,
                   image-confirmed (proprio cannot verify a held brick at the
                   policy's partial close — eval 222505).

    Fail-safe: detector unavailable -> no switch (the VLA keeps the task).
    Camera rule (user 2026-08-10): own wrist is PRIMARY; the head camera is
    consulted only when the wrist lane has no verdict at all.

    Eval cadence note: pi0.5 attempts a grasp every ~3.5 s at full task, so
    entries are dense — late fires are benign (the gate re-evaluates every
    tick); false fires cost one rl_timeout episode.
    """

    # Right-TABLE entry region, link_6 xy in the right-arm base frame — an
    # L-SHAPED UNION of rects, USER-TRACED 2026-08-11 (teleop perimeter demo
    # 20260811_202358_right_table_range): the traced table minus the BIN CORNER
    # (x > ~0.43, y > ~0.10; eval 222505 closed on a bin lip there — entries
    # must never fire over the bins). `region` accepts one rect or a list.
    REGION = ((0.17, 0.43, -0.21, 0.29),     # A: main body
              (0.43, 0.55, -0.17, 0.10))     # B: far-edge strip, bin-free

    def __init__(self, side: str = "right", start_frames: int = 3, success_frames: int = 75,
                 lift_m: float = 0.05, center_frac: float = 0.45,
                 approach_z_min: float = 0.02, approach_z_max: float = 0.10,
                 region=None, strict_wrist: bool = True, confirm_veto: bool = False,
                 stand_veto: bool = False, stand_veto_latch_s: float = 3.0,
                 head_fallback: bool = True, center_y_band=None, bin_guard_xy=None,
                 pre_grasp_width: float = 0.60, require_other_arm_open: bool = False,
                 other_arm_open_width: float = 0.60, enforce_region: bool = True):
        self.side = str(side)
        self.start_frames = max(1, int(start_frames))
        # RL->VLA exit is a SLOW, STRICT BACKSTOP (2026-08-11 review): the
        # VERIFIER is the success authority in both profiles (its success drives
        # the mode switch) — the old 30-tick lenient exit systematically
        # preempted it in the eval loop, so successful attempts left RL before
        # _finalize_episode ran and lost their meta.json outcome. 75 ticks
        # (2.5 s) > verifier window (1 s) + held-lane latency, and the exit now
        # requires an EXPLICIT held=True (never a pending verdict). This
        # matters at full task: the grasp skill fires several times per eval
        # episode (several legos) — every attempt must finalize cleanly.
        self.success_frames = max(1, int(success_frames))
        self.lift_m = max(0.0, float(lift_m))
        self.center_frac = float(center_frac)
        # VERTICAL center band (live run 20260819_030804): a brick UNDER the
        # descending gripper sits at cy ~0.61-0.75*H in the wrist frame (the
        # fin line is at the bottom), so the symmetric center_frac window
        # (cap 0.725*H) missed four otherwise-valid entries by 5-8 px. When
        # set, (y_lo, y_hi) fractions replace the vertical half of the center
        # test; horizontal stays +/-center_frac*W/2. None = legacy symmetric.
        self.center_y_band = (None if center_y_band is None
                              else (float(center_y_band[0]), float(center_y_band[1])))
        # BIN-VETO XY SCOPE (same run): a bin edge peeking at the frame top
        # vetoed a centered, in-band entry while the gripper was at TABLE
        # CENTER xy (0.25, 0.01) — 20 cm from the bin corner. When set,
        # (x_min, y_min): scope the legacy visibility/latch fallback when
        # same-frame target/bin boxes are unavailable. With paired boxes,
        # target overlap vetoes everywhere (including a bin moved onto the
        # table); a separate background bin does not veto. None applies the
        # legacy fallback everywhere. REGION additionally excludes bins when
        # enabled; dual training/evaluation use the camera/bin gate at every XY.
        self.bin_guard_xy = (None if bin_guard_xy is None
                             else (float(bin_guard_xy[0]), float(bin_guard_xy[1])))
        self.approach_z_min = float(approach_z_min)
        self.approach_z_max = float(approach_z_max)
        self.pre_grasp_width = float(pre_grasp_width)
        self.require_other_arm_open = bool(require_other_arm_open)
        self.other_arm_open_width = float(other_arm_open_width)
        if not 0.0 < self.pre_grasp_width <= 1.0:
            raise ValueError("pre_grasp_width must be positive and at most 1.0")
        if not 0.0 < self.other_arm_open_width <= 1.0:
            raise ValueError("other_arm_open_width must be in (0, 1]")
        # region: a single (x0,x1,y0,y1) rect OR a list/tuple of them (union)
        self.enforce_region = bool(enforce_region)
        if not self.enforce_region:
            self.region = None  # explicit unrestricted XY; None with default flag keeps legacy bounds
        elif region is None:
            self.region = self.REGION
        elif len(region) and isinstance(region[0], (list, tuple)):
            self.region = tuple(tuple(r) for r in region)
        else:
            self.region = (tuple(region),)
        # strict_wrist True: SAM3 verdicts are LOCAL and ~1-2 s fresh on this
        # station (no VLM staleness), so the wrist-primary centered gate is
        # viable in training too. False = any-camera-found (vial boot gate).
        self.strict_wrist = bool(strict_wrist)
        self.confirm_veto = bool(confirm_veto)   # ctor compat; no confirm lane
        # BIN VETO (user 2026-08-11: detect legos AND containers): the check_stand
        # lane segments the sorting CONTAINERS on this backend. Eval 222505 closed
        # on the yellow bin's lip and DRAGGED it into the pickup region — the xy
        # region gate cannot catch a moved bin; a recent wrist bin sighting BLOCKS
        # the grasp entry (mirror of the vial stand veto).
        self.stand_veto = bool(stand_veto)
        self.stand_veto_latch_s = float(stand_veto_latch_s)   # yaml-tunable (2026-08-11)
        # head_fallback False = FAIL-CLOSED entry (playbook §4, eval configs):
        # a wrist-lane outage then blocks the switch entirely instead of
        # falling back to the far/weak head camera — eval entries must never
        # ride a fallback lane. Training keeps True (an outage should not
        # wedge the boot approach; the outage watch escalates separately).
        self.head_fallback = bool(head_fallback)
        self._stand_seen_at = -1e9
        self._last_stand_verdict = None       # latch ONCE per fresh verdict object
        self._mode = None
        self._above_count = 0
        self._hold_count = 0
        self._last_block_log = 0.0

    # -- protocol -------------------------------------------------------------
    def reset_entry(self):
        """A rejected action-level entry breaks consecutive approach evidence."""
        self._above_count = 0

    @property
    def entry_candidate(self):
        """Current image/table/open vote, before the consecutive-vote gate."""
        return self._mode == "vla" and self._above_count > 0

    def select(self, obs: dict, mode: str):
        if mode != self._mode:
            self._mode = mode
            self._above_count = 0
            self._hold_count = 0

        if mode == "vla":
            self._update_bin_veto(obs)
            # WARM the wrist + head detect lanes from the first approach tick
            # (throttled internally) so the verdict is cached when the proprio
            # gates pass — a fast descent must not outrun the detector refresh.
            for _cam in (f"{self.side}_wrist_camera", "head_camera"):
                try:
                    detect_vial(obs[_cam]["images"].get("rgb_hd", obs[_cam]["images"]["rgb"]),
                                cam=_cam)
                except Exception:
                    pass
            if self._gripper_above_lego(obs):
                self._above_count += 1
            else:
                self._above_count = 0
            if self._above_count >= self.start_frames:
                return "rl"
            return None

        if mode == "rl":
            if self._holding_lifted(obs):
                self._hold_count += 1
            else:
                self._hold_count = 0
            if self._hold_count >= self.success_frames:
                return "vla"
            return None

        return None

    # -- conditions: proprio-TIMED, image-CONFIRMED, region-GATED ----------------
    def _gripper_above_lego(self, obs: dict) -> bool:
        import math
        try:
            ee = obs[self.side]["ee_pose"]
            x, y, z = float(ee[4]), float(ee[5]), float(ee[6])
            width = gripper_width(obs, side=self.side)
            table_z = table_height_z()
        except Exception:
            return False
        if not all(math.isfinite(v) for v in (x, y, z, width, table_z)):
            return False
        in_region = (not self.enforce_region or any(x0 <= x <= x1 and y0 <= y <= y1
                     for (x0, x1, y0, y1) in self.region))
        in_grasp_zone = (table_z + self.approach_z_min) <= z <= (table_z + self.approach_z_max)
        pre_grasp = width >= self.pre_grasp_width
        if not (in_region and in_grasp_zone and pre_grasp):
            if in_grasp_zone and pre_grasp and not in_region:
                self._log_block(f"outside configured {self.side} pickup region: "
                                f"xyz=({x:.3f},{y:.3f},{z:.3f}), width={width:.3f}")
            return False
        if self.require_other_arm_open:
            other_side = "left" if self.side == "right" else "right"
            try:
                other_width = gripper_width(obs, side=other_side)
            except Exception:
                self._log_block(f"{other_side} gripper state unavailable")
                return False
            if not other_width >= self.other_arm_open_width:
                self._log_block(f"{other_side} gripper is closing/holding; VLA owns this grasp")
                return False
        near_bin = (self.bin_guard_xy is None
                    or (x > self.bin_guard_xy[0] and y > self.bin_guard_xy[1]))
        # IMAGE CONFIRMATION IS MANDATORY (user rule: never proprio-only).
        wrist_cam = f"{self.side}_wrist_camera"
        try:
            rgb = obs[wrist_cam]["images"].get("rgb_hd", obs[wrist_cam]["images"]["rgb"])
            try:
                r = detect_vial(rgb, cam=wrist_cam)
            except TypeError:
                r = detect_vial(rgb)
        except Exception:
            rgb, r = None, None
        if not self.strict_wrist:
            if near_bin and self._bin_vetoed():
                self._log_block("bin veto: recent wrist container verdict")
                return False
            # boot/training loose gate: any consulted camera's cached FOUND confirms
            if r is not None and r.get("found"):
                return True
            rh = self._head(obs)
            if rh is not None and rh.get("found"):
                return True
            self._log_block("no camera sees a lego"
                            if (r is not None or rh is not None) else "no verdict yet")
            return False
        if r is not None:
            if not r.get("found"):
                self._log_block("wrist: no lego")
                return False
            # CENTERED = ANY detected brick near center, in the CACHED frame's
            # own coordinates (2026-08-11 review, two fixes): (a) the verdict
            # may be cached from a 448-px rgb_hd frame while this tick's frame
            # is 224-px (or vice versa) — normalize by the frame dims the boxes
            # were computed in (frame_wh), never the current frame; (b) the
            # primary bbox is the max-SCORE instance anywhere in view — in the
            # multi-brick sort scene the brick under the gripper is often not
            # the top-scoring one, so test every instance for centeredness.
            boxes = r.get("boxes") or ([r["bbox"]] if r.get("bbox") else [])
            wh = r.get("frame_wh")
            centered = []
            if boxes and wh:
                W0, H0 = float(wh[0]), float(wh[1])
                for b in boxes:
                    cx, cy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
                    if self.center_y_band is not None:
                        y_ok = (self.center_y_band[0] * H0 <= cy
                                <= self.center_y_band[1] * H0)
                    else:
                        y_ok = abs(cy - H0 / 2.0) <= self.center_frac * H0 / 2.0
                    if y_ok and abs(cx - W0 / 2.0) <= self.center_frac * W0 / 2.0:
                        centered.append(b)
                if not centered:
                    self._log_block("no lego near wrist-image center (not under gripper)")
                    return False
            # The same-frame geometry owns the target decision. In 205950 a
            # red bin behind a centered green table brick kept the stand latch
            # positive. Visibility alone cannot distinguish that scene from a
            # brick inside a bin. A moved bin still blocks, even outside the
            # calibrated bin corner, when it overlaps a centered target.
            clear = self._target_clear_of_bins(r, centered)
            if clear is False:
                self._log_block("centered LEGO target overlaps a container (same-frame boxes)")
                return False
            if clear is None and near_bin and (self._bin_vetoed() or r.get("bin_visible")):
                self._log_block("bin veto: container visible but target geometry unavailable")
                return False
            return True
        # wrist lane has NO verdict at all (outage): head is the fallback (user
        # camera-cascade rule) so an outage cannot wedge the approach — unless
        # head_fallback is disabled (eval fail-closed, playbook §4).
        if near_bin and self._bin_vetoed():
            self._log_block("bin veto: recent wrist container verdict, wrist target unavailable")
            return False
        if not self.head_fallback:
            self._log_block("wrist no verdict; head fallback DISABLED (fail-closed)")
            return False
        rh = self._head(obs)
        if rh is not None and bool(rh.get("found")):
            return True
        self._log_block("wrist no verdict; head: " + ("not-found" if rh is not None else "unavailable"))
        return False

    @staticmethod
    def _target_clear_of_bins(verdict, targets):
        """True: separated; False: overlapping; None: no usable paired geometry.

        Both sets of boxes must be from the detect lane's SAME captured frame.
        A separate stand-lane box must not be compared across camera motion.
        Treat any overlap (including a bin lip) conservatively; if several
        centered candidates are present, each must be clear of every bin.
        """
        import math

        if "bin_boxes" not in verdict or not targets:
            return None
        try:
            width, height = map(float, verdict["frame_wh"])
            if not (math.isfinite(width) and math.isfinite(height) and width > 0 and height > 0):
                return None

            def checked(boxes):
                result = []
                for box in boxes:
                    x0, y0, x1, y1 = map(float, box)
                    if (not all(math.isfinite(v) for v in (x0, y0, x1, y1))
                            or not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height)):
                        raise ValueError("invalid detection box")
                    result.append((x0, y0, x1, y1))
                return result

            bins, legos = checked(verdict["bin_boxes"]), checked(targets)
        except (KeyError, TypeError, ValueError, OverflowError):
            return None
        return not any(min(b[2], t[2]) >= max(b[0], t[0])
                       and min(b[3], t[3]) >= max(b[1], t[1])
                       for b in bins for t in legos)

    def _update_bin_veto(self, obs) -> None:
        if not self.stand_veto:
            return
        try:
            _cs = check_stand
        except NameError:
            return
        if _cs is None:
            return
        import time as _t
        try:
            rgb = obs[f"{self.side}_wrist_camera"]["images"].get(
                "rgb_hd", obs[f"{self.side}_wrist_camera"]["images"]["rgb"])
            r = _cs(rgb, cam=f"{self.side}_wrist_camera")
        except Exception:
            r = None
        # Latch ONCE PER FRESH VERDICT, and a fresh NEGATIVE clears the latch
        # (verify pass 2026-08-11): the stand lane is now only a BELT over the
        # atomic same-frame bin gate in _gripper_above_lego — a lingering latch
        # after every legitimate bin visit starved eval entries at pi0.5's
        # ~3.5 s cadence. The cache holds the object until the worker replaces
        # it, so identity marks freshness.
        if r is not None and r is not self._last_stand_verdict:
            self._last_stand_verdict = r
            if r.get("stand_visible"):
                self._stand_seen_at = _t.monotonic()
            else:
                self._stand_seen_at = -1e9   # wrist demonstrably bin-free again

    def _bin_vetoed(self) -> bool:
        if not self.stand_veto:
            return False
        import time as _t
        return (_t.monotonic() - self._stand_seen_at) <= self.stand_veto_latch_s

    def _head(self, obs):
        try:
            rgb = obs["head_camera"]["images"].get("rgb_hd", obs["head_camera"]["images"]["rgb"])
            try:
                return detect_vial(rgb, cam="head_camera")
            except TypeError:
                return detect_vial(rgb)
        except Exception:
            return None

    def _holding_lifted(self, obs: dict) -> bool:
        """RL exit condition (STRICT BACKSTOP, see __init__): closed-ish +
        lifted (proprio timing) + an EXPLICIT wrist held=True. A pending or
        absent verdict never counts — the verifier owns success; this exit only
        rescues a wedged verifier, so it must never beat it with less evidence.
        With no held lane at all (offline tests) proprio alone decides."""
        try:
            z = ee_z(obs, side=self.side)
            table_z = table_height_z()
            width = gripper_width(obs, side=self.side)
            if not (width <= 0.55 and z >= table_z + self.lift_m):
                return False
        except Exception:
            return False
        try:
            _hc = held_check
        except NameError:
            _hc = None
        if _hc is None:
            return True
        try:
            rgb = obs[f"{self.side}_wrist_camera"]["images"].get(
                "rgb_hd", obs[f"{self.side}_wrist_camera"]["images"]["rgb"])
            try:
                r = _hc(rgb, cam=f"{self.side}_wrist_camera")
            except TypeError:
                # Camera-less legacy callbacks historically belong to right.
                r = _hc(rgb) if self.side == "right" else None
        except Exception:
            r = None
        return bool(r is not None and r.get("held"))

    def _log_block(self, reason: str) -> None:
        """Rate-limited (3 s) region/image gate log identifying the blocked arm."""
        import time as _t
        now = _t.monotonic()
        if now - self._last_block_log < 3.0:
            return
        self._last_block_log = now
        try:
            from loguru import logger
            logger.info("[selector:{}] entry BLOCKED by {}", self.side, reason)
        except Exception:
            pass
