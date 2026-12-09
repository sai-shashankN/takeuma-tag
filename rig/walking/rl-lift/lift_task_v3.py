"""Contact-driven lift, hold and placement with a timed placement fallback."""

import math

import mujoco
import numpy as np

from contact_geometry import cap_floor_clearance
from lift_task_v2 import LiftTaskV2


HOLD_CURRICULUM = ((0, .10), (500_000, .15), (1_500_000, .22), (3_000_000, .30))


def curriculum_hold(steps):
    return next(seconds for threshold, seconds in reversed(HOLD_CURRICULUM) if steps >= threshold)



# Replant criterion. The original (strict) rule needed the swing shoe at 20-40 N for 100 ms with the cap back down,
# but once the pole carries weight again the shoe takes its normal stance load (~300 N), so it could never be met.
# Default now: cap down (>10 N) with the shoe still seated on its footrest (>=20 N). LIFT_REPLANT_STRICT=1 restores it.
import os as _os
STRICT_REPLANT = _os.environ.get("LIFT_REPLANT_STRICT") == "1"
SEAT_MAX_N = 40. if STRICT_REPLANT else float("inf")

class LiftTaskV3(LiftTaskV2):
    active_recovery = 0.
    phases = ("approach", "lift", "hold", "place", "recovery")
    place_deadline = .60

    def __init__(self):
        super().__init__()
        self.window = .96
        self.next_hold_s = HOLD_CURRICULUM[0][1]
        self.place_ticks = math.ceil(.10 / self.period)
        self.observation_shape = (self.observation_shape[0] + len(self.phases) + 3,)
        self.shoe_pairs = {frozenset(pair): side for side, pair in
                           enumerate(zip(self.rig.shoes, self.rig.pads))}

    def set_hold_goal(self, seconds):
        """Apply the curriculum at the next reset, including in subprocess workers."""
        self.next_hold_s = seconds

    def reset(self, rng, options=None):
        self.hold_s = self.next_hold_s
        self.hold_ticks = math.ceil(self.hold_s / self.period - 1e-9)
        self.phase = "approach"
        self.hold_reached = self.place_reached = self.recovery_reached = False
        self.hold_met = self.place_qualified = self.lifted = False
        self.air_ticks = self.air_reward_ticks = self.seat_ticks = self.ground_ticks = 0
        self.previous_place_potential = 0.
        obs, info = super().reset(rng, options)
        self.previous_shoe = self.shoes[1]
        return obs, info

    def observation(self):
        return np.r_[super().observation(), [self.phase == phase for phase in self.phases],
                     self.hold_s / .30, min(1., self.seat_ticks / self.place_ticks),
                     float(self.place_qualified)].astype(np.float32)

    def hold_eligible(self):
        return self.phase in ("approach", "lift", "hold")

    def slip_onset(self):
        """Per-shoe normal-weighted slip speed and summed excess friction force."""
        m, d = self.m, self.d
        speeds = np.zeros(2)
        excess = np.zeros(2)
        normal_load = np.zeros(2)
        velocities = {}
        for j, con in enumerate(d.contact):
            a, b = con.geom1, con.geom2
            side = self.shoe_pairs.get(frozenset((a, b)))
            if side is None:
                continue
            mujoco.mj_contactForce(m, d, j, self.wrench)
            normal = self.wrench[0]
            if normal <= 0.:
                continue
            for geom in (a, b):
                if geom not in velocities:
                    vel = np.empty(6)
                    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_GEOM, geom, vel, 0)
                    velocities[geom] = vel
            va, vb = velocities[a], velocities[b]
            rel = (va[3:] + np.cross(va[:3], con.pos - d.geom_xpos[a])
                   - vb[3:] - np.cross(vb[:3], con.pos - d.geom_xpos[b]))
            tangents = con.frame.reshape(3, 3)[1:]
            speeds[side] += normal * np.linalg.norm(tangents @ rel)
            normal_load[side] += normal
            ft = self.wrench[1:3]
            magnitude = np.linalg.norm(ft)
            if magnitude > 0.:
                # Directional coefficient of the contact's tangential friction ellipse.
                mu = magnitude / np.linalg.norm(ft / np.maximum(con.friction[:2], 1e-9))
                excess[side] += max(0., magnitude - .8 * mu * normal)
        return speeds / np.maximum(normal_load, 1e-9), excess

    def phase_rewards(self, window_t, clearance, good, fell):
        cap, shoe = self.caps[1], self.shoes[1]
        airborne = cap < 5. and clearance > 0.
        if self.phase == "approach" and window_t >= 0.:
            self.phase = "lift"
        if self.phase in ("lift", "hold"):
            self.air_ticks = self.air_ticks + 1 if airborne else 0
            if self.air_ticks >= 2:
                self.phase = "hold"
                self.hold_reached = self.lifted = True
            self.hold_met |= self.lifted and self.streak >= self.hold_ticks
        potential = np.clip(cap / 20., 0., 1.) - np.clip(clearance / .012, 0., 1.)
        if self.phase in ("lift", "hold") and (self.hold_met or window_t >= self.place_deadline):
            self.phase = "place"
            self.place_reached = True
            self.previous_place_potential = potential
        if self.phase == "place" and window_t >= self.window:
            self.phase = "recovery"
            self.recovery_reached = True

        lifting = self.phase in ("lift", "hold")
        place = self.phase == "place"
        reward_air = lifting and self.air_reward_ticks < self.need and not fell
        if reward_air and airborne:
            self.air_reward_ticks += 1
        placement = .6 * (potential - self.previous_place_potential) if place and self.lifted else 0.
        self.previous_place_potential = potential
        down = cap > 10.
        # Once placed, the shoe can take its normal stance load during recovery.
        self.seat_ticks = self.seat_ticks + 1 if (
            (place or self.phase == "recovery") and self.lifted and down and 20. <= shoe <= SEAT_MAX_N
        ) else 0
        self.place_qualified |= self.seat_ticks >= self.place_ticks
        self.ground_ticks = self.ground_ticks + 1 if down and self.caps[0] > 10. else 0
        timeout = self.k >= self.end_tick and not fell
        replanted = timeout and self.place_qualified and self.ground_ticks >= self.place_ticks
        terms = {
            "approach": .025 * (1. - np.clip(cap / 330., 0., 1.)) if self.phase == "approach" else 0.,
            "hold_proximity": .12 * np.exp(-cap / 60.) if reward_air else 0.,
            "hold_tick": .35 * float(good and airborne) if reward_air else 0.,
            "air_overrun": -.04 if airborne and (place or self.phase == "recovery" or
                                                  (lifting and not reward_air)) else 0.,
            "place_progress": placement,
            "replant": 15. if replanted else 0.,
            "cap_up_timeout": -8. if timeout and cap <= 10. else 0.,
        }
        return terms, replanted

    def score(self, window_t, current, force, slip, good, fell, replant):
        self.force_history[:-1] = self.force_history[1:]
        self.force_history[-1] = np.r_[self.caps, self.shoes]
        clearance = cap_floor_clearance(self.m, self.d, self.rig.tips[1], self.rig.floor)
        terms, replanted = self.phase_rewards(window_t, clearance, good, fell)
        lifting = self.phase in ("lift", "hold")
        active = lifting or self.phase == "place"
        if active:
            self.pull_sum += abs(force)
            self.pull_ticks += 1
        speeds, cone = self.slip_onset()
        cop_error = abs(self.cop - np.clip(self.cop, *self.terrain.cop_band))
        shoe = self.shoes[1]
        reduction = max(0., self.previous_shoe - shoe)
        motor = current[:-1]
        torque = self.d.qfrc_actuator[self.ctx["dofs"]]
        terms.update({
            "shoe_low": -.25 * max(0., (20. - shoe) / 20.) if active else 0.,
            "shoe_high": -.12 * np.clip((shoe - 55.) / 40., 0., 2.) if lifting else 0.,
            "place_shoe_high": -.06 * np.clip((shoe - 40.) / 40., 0., 2.)
            if STRICT_REPLANT and self.phase == "place" and self.caps[1] > 10. and not self.place_qualified else 0.,
            "stance_cop": -.08 * min(3., cop_error / .03) if active else 0.,
            "slip_speed": -.04 * np.minimum(2., speeds / .08).sum(),
            "friction_margin": -.04 * np.minimum(2., cone / 35.).sum(),
            "residual": -.02 * np.mean(motor ** 2),
            "residual_slew": -.03 * np.mean((motor - self.previous[:-1]) ** 2),
            "pull_over_45N": -.03 * (max(0., abs(force) - 45.) / 35.) ** 2 if lifting else 0.,
            "pull_unloads_shoe": .06 * min(force / 45., 1.) * min(reduction / 20., 1.)
            if lifting and self.caps[1] < 5. and clearance > 0. and shoe >= 20. else 0.,
            "effort": -self.terrain.effort_weight * np.sum(torque ** 2) / (self.m.nu * 50. ** 2),
            "fall": -15. if fell else 0.,
        })
        self.shape_rewards(terms, force, clearance, speeds, fell)
        self.previous_shoe = shoe
        terms = {name: float(value) for name, value in terms.items()}
        for name, value in terms.items():
            self.rewards[name] = self.rewards.get(name, 0.) + value
        info = {
            "reward_components": terms, "reward_sums": self.rewards.copy(),
            "phase": self.phase, "hold_reached": bool(self.hold_reached),
            "place_reached": bool(self.place_reached), "recovery_reached": bool(self.recovery_reached),
            "hold_goal_s": self.hold_s, "hold_met": bool(self.hold_met),
            "place_qualified": bool(self.place_qualified), "replanted": bool(replanted),
            "is_success": bool(replanted and self.longest >= self.need),
            "mean_abs_pull_N": self.pull_sum / max(1, self.pull_ticks),
            "fixed_lift_mm": 1000. * self.lift_height,
            "slip_speed_m_s": speeds.tolist(), "friction_excess_N": cone.tolist(),
        }
        self.add_phase_info(info)
        return sum(terms.values()), info

    def shape_rewards(self, terms, force, clearance, speeds, fell):
        pass

    def add_phase_info(self, info):
        pass
