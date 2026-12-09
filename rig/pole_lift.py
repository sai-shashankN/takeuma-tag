"""Single dynamic lift and replant of the right pole, starting from the 70% weight shift.

The plan (JOURNAL.md, "Pole lift"): shift 70% of the load onto the left tip with the gain-scheduled LQR
(weight_transfer.py), then in one short pulse raise the right grip with the right arm while the right leg
follows the footrest up, hold briefly in the air, and put the pole back down. The scheduled double-support
gain keeps balancing throughout; the roll/pitch integrator is frozen during the pulse.

Phases are measured separately (unloading, airborne, touchdown) so a failure can be traced to the first phase
that went wrong before any gain or clearance is changed.

    python rig/pole_lift.py run                        # one 10 mm pulse, prints the summary
    python rig/pole_lift.py run --clearance 0           # control: same profile without the pulse
    python rig/pole_lift.py run --gif rig/walking/pole-lift/lift.gif
"""

import argparse
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from continuous_train import read, write
from standing_lqr import FOLDER as LQR_FOLDER, HOLD
from weight_transfer import FOLDER as SHIFT_FOLDER, ScheduledShift, smooth

FOLDER = LQR_FOLDER.parent / "pole-lift"
TIP_RADIUS = .024


class PoleLift(ScheduledShift):
    """Phases: wait -> lift (planned rise / air / descent) -> landing -> settled -> done.

    Touchdown handoff (after the first replants fell): the first right-tip contact after confirmed flight
    cancels the descent; the grip is blended to the measured pole height over `blend` seconds; only after
    `settle_load` seconds of continuous right-tip load does everything blend back to the stance references.
    The integrator stays frozen and the leg keeps following the footrest until then. The push decay starts at
    the settled contact. A tip that unloads again stays in landing recovery; the lift is never restarted.
    """

    def __init__(self, design, knots, amount=.125, clearance=.010, rise=.15, air=.06, fall=.2,
                 settle=5., ramp=2., hold=3., lift_after=1., extra=0., push=0., push_rise=.3, push_fall=.6,
                 gate=.15, wait=.8, follow=True, press=.002, blend=.1, settle_load=.05, release=.9, decay_from="settled", hold_after=.25, pause_load=20., grip_follow=True, hand_press=.002,
                 done_needs_load=True, palm_latch=False, leg_bias=0., load_target=0., load_gain=0., load_ramp=.25,
                 load_hold=.15, bias_limit=.1, bias_rate=.5, landing_gain=None, landing_blend=.1, landing_exit=.3,
                 relin_every=0, relin_yaw=100., lateral_weight=1e6, sway_weight=1e6, reverse=False, load_knot=None,
                 load_blend=.4, gate_share=.25, gate_hold=.15, seat_load=100., yaw_settle=.5, approach_h=0.,
                 approach_rate=0., descent_press=None, shoe_hold=0., shoe_ticks=2, thaw=False, leg_blend=False,
                 unload_rate=0., unload_band=(20., 50.), unload_max=.15, lift_share=.10,
                 sway_back=0., sway_back_s=.3, ss_gain=None, ss_blend=.036, ss_exit=.1):
        self.push = push
        self.design = design
        super().__init__(design, amount, knots, settle, ramp, hold)
        m = self.model
        self.clearance, self.rise, self.air, self.fall, self.extra = clearance, rise, air, fall, extra
        self.push_start = settle + ramp + lift_after
        self.push_rise, self.push_fall, self.gate, self.wait = push_rise, push_fall, gate, wait
        self.blend, self.settle_load, self.release, self.decay_from = blend, settle_load, release, decay_from
        self.hold_after, self.pause_load = hold_after, pause_load
        self.grip_follow, self.hand_press, self.done_needs_load = grip_follow, hand_press, done_needs_load
        # Option (c): make the replant a load-bearing phase. `leg_bias` is a fixed right-leg extension (rad of knee,
        # hip and ankle pitch compensating so the sole keeps its angle) applied from first contact, used to probe
        # which way the right tip load responds. `load_target` > 0 instead drives the right tip to that share of
        # the tip load with a bounded, rate-limited bias (gain `load_gain` rad per unit share error per s), and
        # the release waits until the tip has carried the target for `load_hold` s.
        self.palm_latch, self.leg_bias, self.load_target, self.load_gain = palm_latch, leg_bias, load_target, load_gain
        self.load_ramp, self.load_hold, self.bias_limit, self.bias_rate = load_ramp, load_hold, bias_limit, bias_rate
        # Landing-only gain (decision 5, step 3): re-linearized after touchdown with a yaw-rate penalty.
        # Blended in over `landing_blend` s once both tips carry load after contact, and back out over
        # `landing_exit` s after the release is done.
        self.landing_gain = None if landing_gain is None else np.asarray(landing_gain)
        self.landing_blend, self.landing_exit = landing_blend, landing_exit
        # Online re-linearization during landing: every `relin_every` control ticks the LQR is re-solved at the
        # current state (12 ms dynamics composed along the real substeps, Riccati warm-started from the last
        # solution). Under the borrowed double-support gain the post-touchdown yaw mode reached |eig| 1.14-1.23
        # although it is only 1.03 open loop; a gain designed at each state stabilized that state.
        self.relin_every, self.relin_yaw = relin_every, relin_yaw
        self.lateral_weight, self.sway_weight = lateral_weight, sway_weight  # same Q terms as the schedule's knots
        self.relin_p, self.relin_k, self.relin_count, self.relin_ticks = None, None, 0, 0
        # Decision 7 (option B): the replant as a reverse weight transfer. From first contact the shift is
        # held at its contact value, then blended over `load_blend` s to the verified double-support knot
        # `load_knot` (default: the shift amount, i.e. the push is removed); the palm stays latched. Only when the
        # right tip has carried >= `gate_share` of the tip load for `gate_hold` s, with the right shoe seated
        # (> `seat_load` N) and the right pole's twist rate below `yaw_settle` rad/s, does the schedule run back to
        # 50/50 over the ramp time while grip and leg ease back to stance. `approach_rate` > 0 slows only the
        # final approach: the planned fall stops `approach_h` above the rest height, then descends at that rate.
        self.reverse, self.load_knot = reverse, amount if load_knot is None else load_knot
        self.load_blend, self.gate_share, self.gate_hold = load_blend, gate_share, gate_hold
        self.seat_load, self.yaw_settle = seat_load, yaw_settle
        self.approach_h, self.approach_rate = approach_h, approach_rate
        self.approach_s = (approach_h + .005) / approach_rate if approach_rate > 0 else 0.
        self.twist_dof = m.jnt_dofadr[m.joint("right_pole_base").id] + 5
        # Decision 8: the right shoe unseated during the descent (148 -> 0 N while the tip was still in the
        # air) and never reseated. The hand still lifts the pole; during the descent the leg presses the shoe
        # `descent_press` m into the board (along the board normal) and, with `shoe_hold` > 0, the planned
        # descent clock pauses whenever the shoe has carried less than `shoe_hold` N for `shoe_ticks` ticks.
        self.descent_press, self.shoe_hold, self.shoe_ticks = descent_press, shoe_hold, shoe_ticks
        self.pole_body = m.body("right_pole").id
        self.thaw, self.leg_blend = thaw, leg_blend
        # Decision 10: unload the right leg before lifting. During the push window the right knee flexes
        # (hip and ankle compensating, sole pitch kept) at up to `unload_rate` rad/s while the right shoe carries
        # more than unload_band[1] N, and extends again below unload_band[0] N. With unloading on, the arm lift
        # starts only once the right tip carries < `lift_share` of the tip load for 2 ticks while the centre of
        # mass is still moving toward the left tip. From liftoff the leg follows the peg (the IK target is the
        # seat recorded at liftoff, which already contains the flexion), so the unload bias is not added again.
        self.unload_rate, self.unload_band, self.unload_max, self.lift_share = unload_rate, unload_band, unload_max, lift_share
        # Decision 11: a deliberate right-to-left sway instead of a plain over-shift. From the push start the
        # shift first eases `sway_back` rad back toward the right over `sway_back_s`, then sweeps to the full push
        # over `push_rise` (the swing), so the centre of mass arrives at the left tip with momentum that the held
        # shift then brakes. sway_back = 0 is the old push.
        self.sway_back, self.sway_back_s = sway_back, sway_back_s
        # Decision 12: single-support gain (single_support.py), blended in over `ss_blend` s once the right
        # tip has carried < 5 N above its resting height for 2 ticks, and out over `ss_exit` s once it has carried
        # > 30 N for 2 ticks again (touchdown latch). The integrator is frozen while it is active.
        self.ss_gain = None if ss_gain is None else np.asarray(ss_gain)
        self.ss_blend, self.ss_exit = ss_blend, ss_exit
        self.grip_site = m.site("right_grip").id
        self.pole_z = m.jnt_qposadr[m.joint("right_pole_base").id] + 2
        names = ("right_hip_pitch", "right_knee", "right_ankle_pitch")
        self.leg_q = [m.jnt_qposadr[m.joint(n).id] for n in names]
        self.leg_v = [m.jnt_dofadr[m.joint(n).id] for n in names]
        self.jac_r = np.zeros((3, m.nv))
        self.follow, self.press = follow, press
        self.reset_lift()

    def reset_lift(self):
        self.phase, self.h, self.frozen, self.seat = "wait", 0., None, None
        self.lift_start = self.lift_end = self.contact_time = self.settled_time = math.inf
        self.gate_time, self.flown, self.loaded_for, self.pole_rest = None, False, 0., 0.
        self.progress, self.low_ticks, self.paused_s = 0., 0, 0.
        self.bias, self.palm_world, self.carried, self.right_share = 0., None, 0., .5
        self.landing_on = self.landing_off = math.inf
        self.theta_contact, self.return_time, self.gate_for = None, math.inf, 0.
        self.shoe_low, self.descent_paused_s, self.contact_info = 0, 0., {}
        self.unload, self.low_share_ticks, self.unload_info = 0., 0, {}
        self.rest_z, self.ss_ticks, self.ss_on, self.ss_off, self.ss_info, self.ss_frozen = None, 0, math.inf, math.inf, {}, None
        self.events = {}

    def planned(self, t):
        """Planned lift of the right grip and footrest, t seconds after liftoff starts."""
        top = self.clearance + self.extra
        if t < self.rise:
            return top * smooth(t / self.rise)
        if t < self.rise + self.air:
            return top
        if self.approach_rate > 0:
            low = self.approach_h
            if t < self.rise + self.air + self.fall:
                return low + (top - low) * (1 - smooth((t - self.rise - self.air) / self.fall))
            return max(-.005, low - self.approach_rate * (t - self.rise - self.air - self.fall))
        return top * (1 - smooth((t - self.rise - self.air) / self.fall))

    def height(self, time):
        return self.h

    def theta(self, time):
        """Held shift plus, with `push`, a brief over-shift that sends the centre of mass toward the left tip
        so the right pole can be unloaded and lifted (70% static leaves the CoM ~94 mm right of the left tip).
        The push is held until the replant has settled, then eased out."""
        if self.reverse and self.theta_contact is not None:
            knot = -self.load_knot  # left shifts are negative
            th = self.theta_contact + (knot - self.theta_contact) * smooth((time - self.contact_time) / self.load_blend)
            if math.isfinite(self.return_time):
                th *= 1 - smooth((time - self.return_time) / self.ramp_s)
            return th
        base = super().theta(time)
        if self.push <= 0 or time < self.push_start:
            return base
        t = time - self.push_start
        if self.sway_back > 0:
            r = self.sway_back / self.push
            up = (-r * smooth(t / self.sway_back_s) if t < self.sway_back_s
                  else -r + (1 + r) * smooth((t - self.sway_back_s) / self.push_rise))
        else:
            up = smooth(t / self.push_rise)
        # Ease the push out from first contact: holding it until the replant settled drove the load back onto
        # the left and lifted the right tip a second time (0.12 s) after the replant.
        if self.decay_from == "contact" and math.isfinite(self.contact_time):
            down = smooth((time - self.contact_time) / self.push_fall)
        elif self.decay_from == "settled_timer":
            # the first surviving replant: push eased over its own push_fall timer from the settled event
            down = smooth((time - self.settled_time) / self.push_fall) if time > self.settled_time else 0.
        elif math.isfinite(self.lift_start):
            # Hold the push through landing and the post-settle hold, then ease it out with the
            # pausable release progress (0.9 s), together with the grip and leg references.
            down = smooth(self.progress)
        else:
            end = self.push_start + self.wait  # never lifted: give up and ease out
            down = smooth((time - end) / self.push_fall) if time > end else 0.
        return base - self.push * up * (1 - down)

    def lifted(self, q, h):
        """Joint references with the right palm raised by h (pole raised with it) and the right shoe either
        following the actual footrest (default) or raised by h on a planned path."""
        m, s = self.model, self.scratch
        s.qpos[:] = q
        mujoco.mj_kinematics(m, s)
        palm = s.site_xpos[self.palms[1]].copy() + [0, 0, h]
        shoe = s.geom_xpos[self.shoe_ids[1]].copy() + [0, 0, h]
        sole = s.geom_xmat[self.shoe_ids[1]].reshape(3, 3)[:, 2].copy()  # keep the sole's tilt
        if self.follow and self.seat is not None:
            # The leg follows the footrest: aim the shoe at where the actual peg is now (relative to the pelvis),
            # seated as it was at liftoff and pressed down by `press`. A planned foot path left the peg:
            # the shoe rose 117 mm above it while the hand had lifted the pole only 15 mm.
            d, pad = self.data, self.pads[1]
            r_peg, r_base = d.geom_xmat[pad].reshape(3, 3), d.xmat[self.body].reshape(3, 3)
            press = self.press
            if self.descent_press is not None and self.phase in ("lift", "landing"):
                press = self.descent_press
            target = d.geom_xpos[pad] + r_peg @ (self.seat[0] - [0, 0, press])
            rel, axis = r_base.T @ (target - d.xpos[self.body]), r_base.T @ (r_peg @ self.seat[1])
            r_ref = s.xmat[self.body].reshape(3, 3)
            followed, tilted = s.xpos[self.body] + r_ref @ rel, r_ref @ axis
            # Reverse transfer: the leg follows the peg until touchdown has settled, then blends back to the stance
            # reference with the palm. Following the peg through the whole 2 s return left the right leg with no
            # stiffness against the pole and the tips started rocking as the release finished.
            w = smooth(self.progress) if self.reverse and self.leg_blend and self.phase == "release" else 0.
            shoe = (1 - w) * followed + w * shoe
            sole = (1 - w) * tilted + w * sole
            sole /= np.linalg.norm(sole)
        if self.palm_latch and self.palm_world is not None and self.phase in ("landing", "settled", "release"):
            # Palm target latched in world coordinates at first contact (expressed relative to the pelvis).
            d = self.data
            r_base, r_ref = d.xmat[self.body].reshape(3, 3), s.xmat[self.body].reshape(3, 3)
            latched = s.xpos[self.body] + r_ref @ (r_base.T @ (self.palm_world - d.xpos[self.body]))
            w = smooth(self.progress) if self.phase == "release" else 0.
            palm = (1 - w) * latched + w * palm
        elif self.grip_follow and self.phase in ("landing", "settled", "release"):
            # After touchdown the palm follows the actual grip (pressing `hand_press` down) instead of a
            # planned height: with the planned target ~1 mm above the grounded pole, the position-controlled
            # arm pulled the pole up and unloaded the right tip (344 -> 54 N) with the CoM standing still.
            # During the release it blends back to the nominal palm target.
            d = self.data
            r_base, r_ref = d.xmat[self.body].reshape(3, 3), s.xmat[self.body].reshape(3, 3)
            grip = d.site_xpos[self.grip_site] - [0, 0, self.hand_press]
            follow = s.xpos[self.body] + r_ref @ (r_base.T @ (grip - d.xpos[self.body]))
            w = smooth(self.progress) if self.phase == "release" else 0.
            palm = (1 - w) * follow + w * palm
        q2 = q.copy()
        q2[self.pole_z] += h
        for _ in range(15):
            s.qpos[:] = q2
            mujoco.mj_kinematics(m, s)
            mujoco.mj_comPos(m, s)
            err = palm - s.site_xpos[self.palms[1]]
            mujoco.mj_jacSite(m, s, self.jac, None, self.palms[1])
            j = self.jac[:, self.arm_v[3:6]]
            for adr, dq in zip(self.arm_q[3:6], j.T @ np.linalg.solve(j @ j.T + 1e-4 * np.eye(3), err)):
                q2[adr] += dq
            # Leg: shoe position (3 rows) plus sole pitch (1 row) on hip pitch, knee and ankle pitch.
            mujoco.mj_jacGeom(m, s, self.jac, self.jac_r, self.shoe_ids[1])
            now = s.geom_xmat[self.shoe_ids[1]].reshape(3, 3)[:, 2]
            e = np.r_[shoe - s.geom_xpos[self.shoe_ids[1]], np.cross(now, sole)[1]]
            j = np.r_[self.jac[:, self.leg_v], self.jac_r[1:2, self.leg_v]]
            for adr, dq in zip(self.leg_q, j.T @ np.linalg.solve(j @ j.T + 1e-4 * np.eye(4), e)):
                q2[adr] += dq
        return q2

    def setpoint(self, time):
        q, u, support = super().setpoint(time)
        if self.phase in ("wait", "done") and abs(self.h) < 1e-9:
            if not self.unload:
                return q, u, support
            q2 = q.copy()
            hip, knee, ankle = self.leg_q
            q2[knee] += self.unload
            q2[hip] -= .5 * self.unload
            q2[ankle] -= .5 * self.unload
            return q2, u + (q2[self.act_q] - q[self.act_q]), support
        q2 = self.lifted(q, self.h)  # also during landing with h ~ 0, so the leg keeps following the footrest
        if self.bias:
            hip, knee, ankle = self.leg_q
            q2[knee] += self.bias          # + extends the knee (range -1.8 .. 0.08)
            q2[hip] -= .5 * self.bias      # hip and ankle share the compensation so hip + knee + ankle stays
            q2[ankle] -= .5 * self.bias    # (the sole keeps its pitch)
        return q2, u + (q2[self.act_q] - q[self.act_q]), support

    def relinearized(self):
        from tvlqr_lift import cost, tick_dynamics  # lazy: tvlqr_lift imports this module
        m, d, nv = self.model, self.data, self.model.nv
        if self.relin_ticks % self.relin_every == 0 or self.relin_k is None:
            if not hasattr(self, "relin_data"):
                self.relin_data = mujoco.MjData(m)
            a, b = tick_dynamics(m, self.relin_data, d.qpos, d.qvel, d.ctrl, d.qacc_warmstart, d.time)
            q = cost(self, d.qpos, self.design, self.lateral_weight, self.sway_weight)
            for dof in (5, 27, 33):
                q[nv + dof, nv + dof] += self.relin_yaw
            r = np.eye(m.nu) * self.design["effort_weight"]
            p = q.copy() if self.relin_p is None else self.relin_p
            for _ in range(5000):
                k = np.linalg.solve(r + b.T @ p @ b, b.T @ p @ a)
                new = q + a.T @ p @ (a - b @ k)
                new = .5 * (new + new.T)
                done = np.max(np.abs(new - p)) < 1e-8 * max(1., np.max(np.abs(p)))
                p = new
                if done:
                    break
            self.relin_p, self.relin_k = p, np.c_[k, np.zeros((m.nu, 2))]  # integrator frozen during landing
            self.relin_count += 1
        self.relin_ticks += 1
        return self.relin_k

    def adjust_gain(self, gain):
        if self.ss_gain is not None and math.isfinite(self.ss_on):
            time = self.data.time
            w = smooth((time - self.ss_on) / self.ss_blend)
            if math.isfinite(self.ss_off):
                w *= 1 - smooth((time - self.ss_off) / self.ss_exit)
            if w > 0:
                return gain + w * (self.ss_gain - gain)
        if self.relin_every > 0 and math.isfinite(self.landing_on) and not math.isfinite(self.landing_off):
            return self.relinearized()
        if self.relin_every > 0 and math.isfinite(self.landing_off) and self.relin_k is not None:
            w = 1 - smooth((self.data.time - self.landing_off) / self.landing_exit)
            return gain + w * (self.relin_k - gain)
        if self.landing_gain is None or not math.isfinite(self.landing_on):
            return gain
        time = self.data.time
        w = smooth((time - self.landing_on) / self.landing_blend)
        if math.isfinite(self.landing_off):
            w *= 1 - smooth((time - self.landing_off) / self.landing_exit)
        return gain + w * (self.landing_gain - gain)

    def advance(self, time):
        """Phase machine, run once per control tick before the LQR."""
        d, dt = self.data, HOLD * self.model.opt.timestep
        _, tips, _ = self.loads()
        right = tips[1]
        if self.phase in ("landing", "settled", "release") and not math.isfinite(self.landing_on)                 and right > 30. and tips[0] > 30.:
            self.landing_on = time
            self.events["landing_gain"] = round(time, 3)
        if self.phase == "done" and math.isfinite(self.landing_on) and not math.isfinite(self.landing_off):
            self.landing_off = time
        self.right_share += dt / (.05 + dt) * (right / max(tips[0] + right, 1.) - self.right_share)
        if self.phase in ("landing", "settled", "release"):
            if self.load_target > 0:
                goal = self.load_target * smooth((time - self.contact_time) / self.load_ramp)
                step = np.clip(self.load_gain * (goal - self.right_share) * dt, -self.bias_rate * dt, self.bias_rate * dt)
                self.bias = float(np.clip(self.bias + step, -self.bias_limit, self.bias_limit))
                self.carried = self.carried + dt if self.right_share >= .9 * self.load_target else 0.
            else:
                self.bias = self.leg_bias
        elif self.phase == "done" and self.bias:
            self.bias *= .9  # fade out after the release
        if self.ss_gain is not None and time >= self.push_start - 1e-9:
            z = float(d.geom_xpos[self.tips[1], 2])
            if self.rest_z is None:
                self.rest_z = z
            lean = math.degrees(math.acos(min(1., d.xmat[self.body, 8])))
            if not math.isfinite(self.ss_on):
                self.ss_ticks = self.ss_ticks + 1 if (right < 5. and z > self.rest_z) else 0
                if self.ss_ticks >= 2:
                    self.ss_on, self.ss_frozen = time, self.integral.copy()
                    self.events["single_support"] = round(time, 3)
                    self.ss_info.update(lean_on_deg=round(lean, 2), lean_max_deg=lean)
                    self.ss_ticks = 0
            elif not math.isfinite(self.ss_off):
                self.ss_info["lean_max_deg"] = round(max(self.ss_info["lean_max_deg"], lean), 2)
                self.ss_ticks = self.ss_ticks + 1 if right > 30. else 0
                if self.ss_ticks >= 2:
                    self.ss_off = time
                    self.events["ss_touchdown"] = round(time, 3)
                    self.ss_info.update(lean_off_deg=round(lean, 2), duration_s=round(time - self.ss_on, 3))
        if self.phase == "wait" and self.unload_rate > 0 and self.push > 0:
            if self.push_start <= time < self.push_start + self.wait:
                shoe = self.loads()[0][1]
                if shoe > self.unload_band[1]:
                    self.unload -= self.unload_rate * dt
                elif shoe < self.unload_band[0]:
                    self.unload += self.unload_rate * dt
                self.unload = float(np.clip(self.unload, -self.unload_max, 0.))
                self.unload_info["shoe_min_N"] = round(min(self.unload_info.get("shoe_min_N", 1e9), shoe), 1)
            else:
                self.unload *= .9  # gave up: extend the leg again
        if self.phase == "wait":
            if self.push > 0 and self.unload_rate > 0:
                share = right / max(tips[0] + right, 1.)
                self.low_share_ticks = self.low_share_ticks + 1 if share < self.lift_share else 0
                mujoco.mj_subtreeVel(self.model, d)
                toward = d.geom_xpos[self.tips[0], :2] - d.geom_xpos[self.tips[1], :2]
                moving = float(d.subtree_linvel[self.body, :2] @ toward) > 0
                start = (self.push_start <= time < self.push_start + self.wait and self.low_share_ticks >= 2 and moving)
                if start:
                    self.unload_info.update(at_lift_rad=round(self.unload, 3), shoe_at_lift_N=round(float(self.loads()[0][1]), 1),
                                            share_at_lift=round(share, 3))
            elif self.push > 0:
                start = (self.push_start <= time < self.push_start + self.wait
                         and right / max(tips[0] + right, 1.) < self.gate)
            else:
                start = time >= self.push_start
            if start and self.clearance > 0:
                self.phase, self.lift_start, self.gate_time = "lift", time, time
                self.events["liftoff_command"] = round(time, 3)
                self.frozen = self.integral.copy()
                pad, shoe = self.pads[1], self.shoe_ids[1]
                r_peg = d.geom_xmat[pad].reshape(3, 3)
                self.seat = (r_peg.T @ (d.geom_xpos[shoe] - d.geom_xpos[pad]),
                             r_peg.T @ d.geom_xmat[shoe].reshape(3, 3)[:, 2])
                self.pole_rest = d.qpos[self.pole_z]
        if self.phase == "lift":
            t = time - self.lift_start - self.descent_paused_s
            if self.shoe_hold > 0 and t > self.rise + self.air:
                shoe = self.loads()[0][1]
                self.shoe_low = self.shoe_low + 1 if shoe < self.shoe_hold else 0
                if self.shoe_low >= self.shoe_ticks and self.descent_paused_s < .5:  # hold the planned descent until the shoe carries load again
                    self.descent_paused_s += dt
                    t -= dt
            self.h = self.planned(t)
            if right < 1.:
                self.flown = True
                self.events.setdefault("flight", round(time, 3))
            descending = t > self.rise + self.air
            if (self.flown and descending and right > 5.) or t >= self.rise + self.air + self.fall + self.approach_s:
                if self.reverse:
                    self.theta_contact = self.theta(time)
                self.phase, self.contact_time, self.h_contact = "landing", time, self.h
                self.h_measured = d.qpos[self.pole_z] - self.pole_rest
                self.events["contact"] = round(time, 3)
                r = d.xmat[self.body].reshape(3, 3)
                self.contact_info = {
                    "rider_yaw_deg": round(math.degrees(math.atan2(r[1, 0], r[0, 0])), 2),
                    "pole_tilt_deg": round(math.degrees(math.acos(min(1., d.xmat[self.pole_body, 8]))), 2),
                    "right_shoe_N": round(float(self.loads()[0][1]), 1)}
                self.palm_world = d.site_xpos[self.palms[1]].copy()
        elif self.phase == "landing":
            w = smooth((time - self.contact_time) / self.blend)
            self.h = self.h_contact + (min(self.h_measured, self.h_contact) - self.h_contact) * w
            self.loaded_for = self.loaded_for + dt if right > 30. else 0.
            if self.reverse:
                feet = self.loads()[0]
                ok = (self.right_share >= self.gate_share and feet[1] > self.seat_load
                      and abs(d.qvel[self.twist_dof]) < self.yaw_settle)
                self.gate_for = self.gate_for + dt if ok else 0.
                if self.gate_for >= self.gate_hold - 1e-9:
                    self.phase, self.settled_time, self.h_settled = "release", time, self.h
                    self.return_time = time
                    self.events["settled"] = self.events["release"] = round(time, 3)
            carried = self.load_target <= 0 or self.carried >= self.load_hold
            if self.reverse:
                pass
            elif self.loaded_for >= self.settle_load and time - self.contact_time >= self.blend and carried:
                self.phase, self.settled_time, self.h_settled = "settled", time, self.h
                self.events["settled"] = round(time, 3)
        if self.phase == "settled":
            # Hold everything (push, measured-grip reference, foot press) before releasing.
            if time - self.settled_time >= self.hold_after - 1e-9:
                self.phase = "release"
                self.events["release"] = round(time, 3)
        if self.phase == "release":  # same tick as `settled` when hold_after is 0
            # Ease grip, leg and push back to stance over `release` s; pause while the right tip is unloading.
            self.h = self.h_settled * (1 - smooth(self.progress))
            if self.reverse and self.progress >= 1. and time >= self.return_time + self.ramp_s:
                self.phase, self.h, self.seat, self.lift_end = "done", 0., None, time
                self.events["done"] = round(time, 3)
            elif self.reverse:
                self.progress = min(1., self.progress + dt / self.release)
            elif self.progress >= 1. and (not self.done_needs_load or (right > 50. and tips[0] > 50.)):
                self.phase, self.h, self.seat, self.lift_end = "done", 0., None, time
                self.events["done"] = round(time, 3)
            else:
                self.low_ticks = self.low_ticks + 1 if right < self.pause_load else 0
                if self.low_ticks >= 2:
                    self.paused_s += dt
                else:
                    self.progress = min(1., self.progress + dt / self.release)

    def targets(self, policy=None):
        time = self.data.time
        if time == 0.:
            self.reset_lift()
        self.advance(time)
        super().targets(policy)
        if self.ss_frozen is not None and math.isfinite(self.ss_on) and not math.isfinite(self.ss_off):
            self.integral = self.ss_frozen.copy()
        frozen = ("lift", "landing", "settled") if self.reverse and self.thaw else ("lift", "landing", "settled", "release")
        if self.phase in frozen:
            self.integral = self.frozen.copy()  # integrator frozen until the replant has settled
        # Reverse transfer: the return to 50/50 takes the whole ramp (2 s). With the integrator frozen over it the
        # rider's pitch drifted 4 -> 9 deg and diverged right after; `thaw` runs it again once both tips carry load.


def trial(design, knots, observer=None, tail=2., **kw):
    rig = PoleLift(design, knots, **kw)
    m, d = rig.model, rig.data
    tip_r, tip_l = rig.tips[1], rig.tips[0]
    seconds = rig.settle + 2 * rig.ramp_s + rig.hold + tail
    rows = []
    start_left = []
    pole_r = m.body("right_pole").id
    heading = []  # right footrest heading change from the liftoff command, deg (gate: within 10 deg)

    def watch(arena, sample):
        time, _, foot_l, foot_r, load_l, load_r = sample
        if not start_left and time >= min(rig.lift_start, rig.push_start):
            start_left.append(d.geom_xpos[tip_l, :2].copy())
            start_left.append(d.geom_xpos[tip_r, 2])  # resting height (the soft contact sinks ~3 mm)
        clearance = d.geom_xpos[tip_r, 2] - (start_left[1] if start_left else TIP_RADIUS)
        yaw = math.degrees(math.atan2(d.xmat[pole_r, 3], d.xmat[pole_r, 0]))
        if math.isfinite(rig.lift_start) and time >= rig.lift_start:
            if not heading:
                heading.append(yaw)
            heading.append(time)
            heading.append((yaw - heading[0] + 180.) % 360. - 180.)
        mujoco.mj_subtreeVel(m, d)
        com = d.subtree_com[rig.body]
        com_left = com[1] - d.geom_xpos[tip_l, 1]
        drift = float(np.linalg.norm(d.geom_xpos[tip_l, :2] - start_left[0])) if start_left else 0.
        lean = math.degrees(math.acos(min(1., d.xmat[rig.body, 8])))
        clipped = float(np.mean(np.isclose(np.abs(d.ctrl), np.abs(m.actuator_ctrlrange).max(axis=1))))
        rows.append((time, foot_l, foot_r, load_l, load_r, clearance, com_left, d.subtree_linvel[rig.body, 1],
                     drift, lean, rig.height(time), clipped))
        if observer:
            observer(arena, sample, rows[-1], rig)

    result = rig.run(None, seconds, observer=watch)
    r = np.asarray(rows)
    t = r[:, 0]
    share = r[:, 3] / np.maximum(r[:, 3] + r[:, 4], 1.)
    # 0.1 s moving average for the end-of-run range: single-tick contact spikes are not a load share
    smooth_share = np.convolve(share, np.ones(8) / 8, mode="same")
    first = min(rig.lift_start, rig.push_start)
    pre = (t >= first - .5) & (t < first)
    pulse = (t >= first) & (t < rig.settle + rig.ramp_s + rig.hold)  # through the full recovery, until the return
    landed = t >= rig.contact_time
    relift = landed & (r[:, 4] < 1.)
    air = pulse & ~landed & (r[:, 4] < 1.) & (r[:, 5] > .001)
    after_return = t >= seconds - 2.
    weight = rig.weight
    dt = HOLD * m.opt.timestep
    # longest airborne stretch with at least the planned clearance
    best = run = 0
    for ok in pulse & ~landed & (r[:, 4] < 1.) & (r[:, 5] >= .0095):
        run = run + 1 if ok else 0
        best = max(best, run)
    # Decision 11 transfer-only check: CoM within 25 mm of the left tip (lateral), lateral speed < 0.08 m/s,
    # right-tip share < 10% and both shoes > 30 N, longest continuous window
    over = (np.abs(r[:, 6]) <= .025) & (np.abs(r[:, 7]) < .08) & (1 - share < .10) & (r[:, 1] > 30.) & (r[:, 2] > 30.)
    best_over = run = 0
    for ok in over:
        run = run + 1 if ok else 0
        best_over = max(best_over, run)
    best3 = run = 0  # replant gate: >= 3 mm of clearance for >= 50 ms
    for ok in pulse & ~landed & (r[:, 4] < 1.) & (r[:, 5] >= .003):
        run = run + 1 if ok else 0
        best3 = max(best3, run)
    summary = {
        "transfer_window_s": round(best_over * dt, 3),
        "com_left_closest_mm": round(1000 * float(r[t >= rig.push_start, 6].max()), 1) if (t >= rig.push_start).any() else None,
        "right_share_min": round(float((1 - share)[t >= rig.push_start].min()), 3) if (t >= rig.push_start).any() else None,
        "clear_3mm_longest_s": round(best3 * dt, 3),
        "events": rig.events, "phase_end": rig.phase, "leg_bias": rig.leg_bias, "load_target": rig.load_target,
        "right_tip_load_after_contact_N": round(float(r[(t >= rig.contact_time) & (t < rig.contact_time + .3), 4].mean()), 1)
        if math.isfinite(rig.contact_time) else None, "contact_info": rig.contact_info, "unload_info": rig.unload_info, "single_support": rig.ss_info, "descent_paused_s": round(rig.descent_paused_s, 3),
        "right_shoe_min_descent_N": round(float(r[(t >= rig.lift_start + rig.rise + rig.air) & (t < rig.contact_time), 2].min()), 1)
        if math.isfinite(rig.contact_time) and ((t >= rig.lift_start + rig.rise + rig.air) & (t < rig.contact_time)).any() else None,
        "right_shoe_min_after_contact_N": round(float(r[(t >= rig.contact_time) & (t < rig.contact_time + .15), 2].min()), 1)
        if math.isfinite(rig.contact_time) else None,
        "release_s": rig.release, "release_paused_s": round(rig.paused_s, 3),
        "second_liftoff_s": round(float(relift.sum() * dt), 3),
        "footrest_heading_max_deg": round(max((abs(v) for tt, v in zip(heading[1::2], heading[2::2])
                                                if tt <= rig.contact_time + .3), default=0.), 1),
        "push_rad": rig.push, "gate": rig.gate, "lift_triggered_s": rig.gate_time if rig.push > 0 else rig.lift_start,
        "clearance_target_mm": 1000 * rig.clearance, "rise_s": rig.rise, "air_s": rig.air, "fall_s": rig.fall,
        "seconds": result["seconds"], "fell": result["fell"],
        "share_before_lift": round(float(share[pre].mean()), 3) if pre.any() else None,
        "right_tip_min_load_N": round(float(r[pulse, 4].min()), 1) if pulse.any() else None,
        "airborne_s": round(float(air.sum() * dt), 3),
        "clear_10mm_longest_s": round(best * dt, 3),
        "max_clearance_mm": round(1000 * float(r[pulse & ~landed, 5].max()), 1) if (pulse & ~landed).any() else None,
        "right_shoe_min_N": round(float(r[pulse, 2].min()), 1) if pulse.any() else None,
        "left_tip_min_N": round(float(r[pulse, 3].min()), 1) if pulse.any() else None,
        "left_tip_drift_mm": round(1000 * float(r[pulse, 8].max()), 1) if pulse.any() else None,
        "com_vs_left_tip_mm": [round(1000 * float(r[pulse, 6].min()), 1), round(1000 * float(r[pulse, 6].max()), 1)] if pulse.any() else None,
        "lean_peak_deg": round(float(r[:, 9].max()), 1),
        "share_end": round(float(share[after_return].mean()), 3) if after_return.any() and not result["fell"] else None,
        "share_end_range": [round(float(smooth_share[after_return][4:-4].min()), 3), round(float(smooth_share[after_return][4:-4].max()), 3)]
        if after_return.any() and not result["fell"] else None,
        "ctrl_clipped_max": round(float(r[:, 11].max()), 3),
    }
    summary["completed"] = bool(not result["fell"] and result["seconds"] >= seconds - .003)
    summary["replant_ok"] = bool(summary["completed"] and summary["clear_3mm_longest_s"] >= .05 and summary["second_liftoff_s"] == 0
                                 and summary["max_clearance_mm"] is not None and summary["max_clearance_mm"] >= 3.
                                 and summary["footrest_heading_max_deg"] <= 10. and (summary["left_tip_drift_mm"] or 0) <= 10.
                                 and summary["share_end_range"] and .45 <= summary["share_end_range"][0]
                                 and summary["share_end_range"][1] <= .55)
    summary["success"] = bool(summary["completed"] and summary["clear_10mm_longest_s"] >= .05
                              and (summary["left_tip_drift_mm"] or 0) <= 10.
                              and summary["share_end_range"] and .45 <= summary["share_end_range"][0]
                              and summary["share_end_range"][1] <= .55)
    return summary, r


def render(design, knots, path, **kw):
    from PIL import Image, ImageDraw, ImageFont
    frames, state = [], {"renderer": None, "next": 0.}
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = [.06, 0., .8]
    camera.distance, camera.azimuth, camera.elevation = 3.6, -150., -6.
    font, small = ImageFont.load_default(size=21), ImageFont.load_default(size=15)

    def observe(arena, sample, row, rig):
        time = row[0]
        slow = rig.push_start - .3 <= time < min(rig.lift_end, rig.push_start + 2.) + .5  # slow motion around the pulse
        if state["renderer"] is None:
            state["renderer"] = mujoco.Renderer(arena.model, width=840, height=560)
        if time < state["next"]:
            return
        state["next"] += 1 / 24 / (5 if slow else 1)
        r = state["renderer"]
        r.update_scene(arena.data, camera=camera)
        frame = Image.fromarray(r.render())
        draw = ImageDraw.Draw(frame)
        draw.rectangle((0, 0, frame.width, 64), fill="#17221e")
        title = "Right pole lift and replant" + ("   (slow motion x5)" if slow else "")
        draw.text((18, 8), title, font=font, fill="#edf0e7")
        draw.text((18, 36), f"{time:.2f} s   tips {row[3]:.0f} / {row[4]:.0f} N   right tip clearance "
                  f"{1000 * max(row[5], 0):.1f} mm   footrests {row[1]:.0f} / {row[2]:.0f} N", font=small, fill="#c0d4c6")
        total = max(row[3] + row[4], 1.)
        x0, y0, w = 18, frame.height - 34, frame.width - 36
        draw.rectangle((x0, y0, x0 + w, y0 + 16), fill="#2a3531")
        draw.rectangle((x0, y0, x0 + int(w * row[3] / total), y0 + 16), fill="#36a083")
        draw.line((x0 + w // 2, y0 - 4, x0 + w // 2, y0 + 20), fill="#edf0e7", width=2)
        draw.text((x0, y0 - 20), f"left {row[3] / total:.0%}", font=small, fill="#edf0e7")
        draw.text((x0 + w - 80, y0 - 20), f"right {row[4] / total:.0%}", font=small, fill="#edf0e7")
        frames.append(frame)

    summary, _ = trial(design, knots, observer=observe, **kw)
    if state["renderer"] is not None:
        state["renderer"].close()
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=42, loop=0)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("run", "sweep"))
    parser.add_argument("--controller", type=Path, default=LQR_FOLDER / "lqr-controller.json")
    parser.add_argument("--schedule", type=Path, default=SHIFT_FOLDER / "schedule-left-sway1e6-fine.json")
    parser.add_argument("--amount", type=float, default=.125)
    parser.add_argument("--clearance", type=float, nargs="+", default=[.010])
    parser.add_argument("--extra", type=float, default=0., help="additional planned lift beyond the clearance, m")
    parser.add_argument("--push", type=float, nargs="+", default=[0.], help="over-shift before the lift, rad (0 = timed lift, no push)")
    parser.add_argument("--gate", type=float, default=.15, help="lift when the right tip carries less than this share")
    parser.add_argument("--push-rise", type=float, default=.3)
    parser.add_argument("--push-fall", type=float, default=.6)
    parser.add_argument("--release", type=float, nargs="+", default=[.9], help="release duration(s) after the replant, s")
    parser.add_argument("--hold-after", type=float, default=.25)
    parser.add_argument("--palm-latch", action="store_true")
    parser.add_argument("--reverse", action="store_true", help="decision 7: replant as a reverse weight transfer")
    parser.add_argument("--load-knot", type=float, default=None)
    parser.add_argument("--load-blend", type=float, default=.4)
    parser.add_argument("--gate-share", type=float, default=.25)
    parser.add_argument("--approach-h", type=float, default=0.)
    parser.add_argument("--approach-rate", type=float, default=0.)
    parser.add_argument("--tail", type=float, default=2.)
    parser.add_argument("--descent-press", type=float, default=None)
    parser.add_argument("--shoe-hold", type=float, default=0.)
    parser.add_argument("--thaw", action="store_true", help="reverse mode: integrator runs during the return")
    parser.add_argument("--unload-rate", type=float, default=0., help="decision 10: right-leg unload rate, rad/s")
    parser.add_argument("--unload-max", type=float, default=.15)
    parser.add_argument("--lift-share", type=float, default=.10)
    parser.add_argument("--wait", type=float, default=.8, help="push window in which the lift may start, s")
    parser.add_argument("--sway-back", type=float, default=0., help="decision 11: first ease this far back right, rad")
    parser.add_argument("--sway-back-s", type=float, default=.3)
    parser.add_argument("--ss-gain", type=Path, help="decision 12: single-support gain file from single_support.py")
    parser.add_argument("--ss-blend", type=float, default=.036)
    parser.add_argument("--ss-exit", type=float, default=.1)
    parser.add_argument("--leg-blend", action="store_true", help="reverse mode: leg blends from peg-following to stance in the release")
    parser.add_argument("--landing-gain", type=Path, help="JSON with a 'gain' matrix used after touchdown")
    parser.add_argument("--relin-every", type=int, default=0, help="re-solve the LQR at the current state every N ticks during landing")
    parser.add_argument("--relin-yaw", type=float, default=100.)
    parser.add_argument("--leg-bias", type=float, nargs="+", default=[0.])
    parser.add_argument("--load-target", type=float, default=0.)
    parser.add_argument("--load-gain", type=float, default=0.)
    parser.add_argument("--load-ramp", type=float, default=.25)
    parser.add_argument("--pause-load", type=float, default=20.)
    parser.add_argument("--no-grip-follow", action="store_true", help="after touchdown keep the planned palm height")
    parser.add_argument("--decay-from", choices=("contact", "settled", "settled_timer"), default="settled")
    parser.add_argument("--no-follow", action="store_true", help="planned foot path instead of following the footrest")
    parser.add_argument("--rise", type=float, default=.15)
    parser.add_argument("--air", type=float, default=.06)
    parser.add_argument("--fall", type=float, default=.2)
    parser.add_argument("--gif", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    design, knots = read(args.controller), read(args.schedule)["knots"]
    FOLDER.mkdir(parents=True, exist_ok=True)
    results = []
    for clearance, push, release, bias in [(c, p, r, b) for c in args.clearance for p in args.push for r in args.release
                                           for b in args.leg_bias]:
        kw = dict(amount=args.amount, clearance=clearance, rise=args.rise, air=args.air, fall=args.fall, extra=args.extra,
                  push=push, gate=args.gate, push_rise=args.push_rise, push_fall=args.push_fall, follow=not args.no_follow, decay_from=args.decay_from, release=release, hold_after=args.hold_after,
                  grip_follow=not args.no_grip_follow, palm_latch=args.palm_latch, leg_bias=bias,
                  load_target=args.load_target, load_gain=args.load_gain, load_ramp=args.load_ramp,
                  pause_load=args.pause_load, reverse=args.reverse, load_knot=args.load_knot,
                  load_blend=args.load_blend, gate_share=args.gate_share, approach_h=args.approach_h,
                  approach_rate=args.approach_rate, descent_press=args.descent_press, shoe_hold=args.shoe_hold, thaw=args.thaw, leg_blend=args.leg_blend,
                  unload_rate=args.unload_rate, unload_max=args.unload_max, lift_share=args.lift_share, wait=args.wait,
                  sway_back=args.sway_back, sway_back_s=args.sway_back_s,
                  ss_gain=read(args.ss_gain)["gain"] if args.ss_gain else None, ss_blend=args.ss_blend, ss_exit=args.ss_exit,
                  landing_gain=read(args.landing_gain)["gain"] if args.landing_gain else None,
                  relin_every=args.relin_every, relin_yaw=args.relin_yaw)
        if args.gif:
            summary = render(design, knots, args.gif, **kw)
        else:
            summary = trial(design, knots, tail=args.tail, **kw)[0]
        results.append(summary)
        print(json.dumps(summary), flush=True)
    if args.report:
        write(args.report, {"controller": str(args.controller).replace("\\", "/"),
                            "schedule": str(args.schedule).replace("\\", "/"), "results": results})


if __name__ == "__main__":
    main()
