"""Distance-conditioned PPO task using the native v10 lift and the v11b carry."""

from math import ceil

import mujoco
import numpy as np

from contact_geometry import cap_floor_clearance
from forward_step import ForwardStep, smooth
from lift_snapshot import LiftState
from lift_task_v4 import GAMMA
from lift_task_v8 import window_time
from lift_v10 import LiftTaskV10
from step_policy import PolicyStep, policy_defaults


DISTANCES = (0, 1, 2, 3, 5, 8, 12, 20, 30, 45, 60)
STRICT_DISTANCES = DISTANCES[4:]
# Signed terminal dy of the loose-success 5 mm replants from v12d's 4.5M checkpoint.
NATURAL_LATERAL_BIAS_M = .006636
FULL_REFERENCE_MM = 20.
FIRST_FULL_CARRY_GATE_MM = 12.
LIFT_BRIDGE_ANCHOR_MM = 1.
LIFT_BRIDGE_FADE_MM = 5.
LIFT_BRIDGE_RAMP_S = .30
PHASES = ("approach", "lift", "carry", "place", "transfer")
STABLE_S = .150
ZERO_CARRY_S = .100
OBS_EXTRA = 3 + len(PHASES)
CARRY_ACTUATORS = ("right_hip_pitch", "right_shoulder_pitch", "right_elbow")


def sample_distance(rng, earned, probability, distances=DISTANCES):
    index = distances.index(earned)
    if index + 1 < len(distances) and rng.random() < probability:
        return distances[index + 1]
    return distances[int(rng.integers(index + 1))]


def step_band(distance):
    lower = max(.002, .5 * distance)
    upper = distance + max(.005, .25 * distance)
    bias = NATURAL_LATERAL_BIAS_M * np.clip((.060 - distance) / .040, 0., 1.)
    return lower, upper, bias, .010 if distance < .020 else .008


def placement_error(displacement, band):
    dx, dy = displacement
    lower, upper, bias, lateral_tol = band
    return float(max(0., lower - dx, dx - upper) + max(0., abs(dy - bias) - lateral_tol))


class StepState(LiftState):
    static = LiftState.static | {"geometry", "params", "shift_table", "step_callback"}


class StepTaskV12(LiftTaskV10):
    stage = PolicyStep.stage
    project_carry = PolicyStep.project_carry
    bridge_ramp_s = LIFT_BRIDGE_RAMP_S

    def __init__(self, pull_tau_ms=0, continuous=True, residual_ema=0., action_rate_all=0., torso_rate=0.,
                 near_lift_bridge=True, strict_step=False, reach_by_touchdown=False, reach_ticks=None,
                 reach_reward=0., carry_authority=0.):
        if reach_ticks is not None and (reach_ticks < 1 or reach_by_touchdown):
            raise ValueError("reach_ticks must be positive and cannot be combined with reach_by_touchdown")
        if not np.isfinite(reach_reward) or reach_reward < 0.:
            raise ValueError("reach_reward must be finite and nonnegative")
        if not np.isfinite(carry_authority) or carry_authority < 0.:
            raise ValueError("carry_authority must be finite and nonnegative")
        super().__init__(pull_tau_ms=pull_tau_ms)
        if not np.isfinite([residual_ema, action_rate_all, torso_rate]).all() or not (
                0. <= residual_ema <= 1. and min(action_rate_all, torso_rate) >= 0.):
            raise ValueError("EMA must be in [0, 1] and penalty weights must be finite and nonnegative")
        self.continuous = continuous
        self.near_lift_bridge = near_lift_bridge and continuous
        self.residual_ema = residual_ema
        self.action_rate_all = action_rate_all
        self.torso_rate = torso_rate
        self.strict_step = strict_step
        self.reach_by_touchdown = reach_by_touchdown
        self.reach_ticks = reach_ticks
        self.reach_reward = reach_reward
        self.carry_authority = carry_authority
        self.carry_actuators = tuple(self.m.actuator(name).id for name in CARRY_ACTUATORS) if carry_authority else ()
        self.policy_action_shape = (self.action_shape[0] + len(self.carry_actuators),)
        self.geometry = ForwardStep()
        self.geometry.d = self.d
        self.params = policy_defaults()
        self.observation_shape = (self.observation_shape[0] + OBS_EXTRA,)

    def reset(self, rng, options=None):
        options = options or {}
        self.distance_mm = float(options.get("distance_mm", 0))
        if not 0. <= self.distance_mm <= DISTANCES[-1]:
            raise ValueError("distance must be in [0, 60] mm")
        self.distance = self.distance_mm / 1000.
        self.placement_band = step_band(self.distance)
        self.strength = smooth(self.distance_mm / FULL_REFERENCE_MM) if self.continuous else float(bool(self.distance_mm))
        self.native_gate = self.distance_mm < FIRST_FULL_CARRY_GATE_MM if self.continuous else not self.distance_mm
        self.set_hold_goal(.15)
        self.start_carry = None
        self.bridge_release_s = None
        self.last_offset = np.zeros(self.m.nv)
        self.planned_gap = None
        self.step_phase = "approach"
        self.stable_ticks = self.best_stable_ticks = self.carry_ticks = self.good_ticks = self.dip_ticks = self.max_dip = 0
        self.inplace_ticks = self.inplace_dips = self.best_inplace_ticks = 0
        self.scuff_ticks = self.loaded_carry_ticks = 0
        self.min_carry_gap = float("inf")
        self.landing_error = None
        self.landing_displacement = None
        self.placement_potential = 0.
        self.reach_potential = 0.
        self.reach_landing_at = None
        self.previous_forward = 0.
        self.carry_delta = None
        self.consecutive_lean = 0
        self.previous_step_action = np.zeros(self.action_shape)
        self.step_sums = {}
        self.inplace_sums = {}
        self.smoothing_sums = {}
        self.ema_motor = None
        self.previous_raw_action = None
        self.zero_shaping = bool(options.get("zero_shaping", False))
        obs, info = super().reset(rng, options)
        self.anchors = self.geometry.points(self.d)
        self.goal = self.anchors[1, :2] + [self.distance, 0.]
        self.ready_q = self.d.qpos.copy()
        return obs, info

    def clock(self):
        return float(window_time(self, self.k - self.peak_tick))

    def support_distance_mm(self):
        """Keep the proven small-lift support corrections as forward reach increases."""
        distance = self.distance_mm
        if not self.near_lift_bridge or not LIFT_BRIDGE_ANCHOR_MM < distance < FIRST_FULL_CARRY_GATE_MM:
            return distance
        fade = smooth((distance - LIFT_BRIDGE_FADE_MM) / (FIRST_FULL_CARRY_GATE_MM - LIFT_BRIDGE_FADE_MM))
        return LIFT_BRIDGE_ANCHOR_MM + (distance - LIFT_BRIDGE_ANCHOR_MM) * fade

    def planned_distance_mm(self, t):
        """Release the rest of the requested reach after the native hold succeeds."""
        distance = self.distance_mm
        support = self.support_distance_mm()
        if support == distance:
            return distance
        if self.bridge_release_s is None:
            return support
        ramp_s = self.bridge_ramp_s
        if self.reach_ticks is not None:
            ramp_s = self.reach_ticks * self.period
        elif self.reach_by_touchdown and self.start_carry is not None:
            # The cap typically contacts in early descent, before the place phase ends.
            early_descent_ticks = 3
            deadline = self.start_carry + self.params.carry_s + early_descent_ticks * self.period
            ramp_s = min(ramp_s, max(early_descent_ticks * self.period, deadline - self.bridge_release_s))
        release = smooth((t - self.bridge_release_s) / ramp_s)
        return support + (distance - support) * release

    def observation(self):
        t = self.clock()
        earliest = self.params.policy_carry_at_s
        remaining = 1. if self.start_carry is None else np.clip(
            (self.start_carry + self.params.carry_s - t) / self.params.carry_s, 0., 1.)
        phase = np.array([self.stage(t) == name for name in PHASES], dtype=float)
        if self.continuous and self.distance_mm:
            native = np.array([t < 0., t >= 0., False, False, False])
            phase = native + self.strength * (phase - native)
            remaining = 1. + self.strength * (remaining - 1.)
        return np.r_[super().observation(), self.distance_mm / 60., np.clip((earliest - t) / .25, -1., 1.),
                     remaining, phase].astype(np.float32)

    def adjust_reference(self, offset, q_ref, v_ref, u_ref):
        super().adjust_reference(offset, q_ref, v_ref, u_ref)
        self.ready_q = q_ref.copy()
        if self.start_carry is not None:
            planned = self.planned_distance_mm(self.clock())
            support = self.support_distance_mm()
            if planned == self.distance_mm and support == self.distance_mm:
                self.project_carry(offset, q_ref, v_ref, u_ref, strength=self.strength)
            else:
                old_distance, old_goal = self.distance, self.goal
                self.distance = planned / 1000.
                self.goal = self.anchors[1, :2] + [self.distance, 0.]
                try:
                    self.project_carry(offset, q_ref, v_ref, u_ref, strength=smooth(support / FULL_REFERENCE_MM))
                finally:
                    self.distance, self.goal = old_distance, old_goal

    def phase_rewards(self, window_t, clearance, good, fell):
        terms, replanted = super().phase_rewards(window_t, clearance, good, fell)
        if (self.near_lift_bridge and LIFT_BRIDGE_ANCHOR_MM < self.distance_mm < FIRST_FULL_CARRY_GATE_MM
                and self.hold_met and not fell and self.bridge_release_s is None):
            self.bridge_release_s = window_t + self.period
        return terms, replanted

    def seated_sample(self, cap, shoe, gap, scuff):
        return cap < 5. and gap > .002 and not scuff and 20. <= shoe <= 40.

    def commands(self, a, window_t, level, rate):
        command = super().commands(a, window_t, level, rate)
        if self.carry_delta is None:
            return command
        force, height, height_rate, residual, current = command
        envelope = np.clip(min(window_t / .12, (self.window - window_t) / .12), 0., 1.)
        actuators = list(self.carry_actuators)
        added = envelope * self.carry_delta
        residual[actuators] += added
        normalized = added / self.residual_limit[actuators]
        current[actuators] += normalized
        if self.effective_motor_history is not None:
            self.effective_motor_history[actuators] += normalized
        return force, height, height_rate, residual, current

    def step(self, action):
        action = np.asarray(action)
        if action.shape not in (self.action_shape, self.policy_action_shape):
            raise ValueError(f"expected legacy actions {self.action_shape} or policy actions {self.policy_action_shape}")
        extra = action[self.action_shape[0]:]
        action = action[:self.action_shape[0]]
        self.carry_delta = None
        raw_action = action
        if self.residual_ema:
            raw_action = np.clip(np.asarray(action, dtype=np.float64), -1., 1.)
            action = raw_action.copy()
            motors = raw_action[:self.m.nu]
            if self.ema_motor is None:
                self.ema_motor = motors.copy()
            else:
                self.ema_motor += self.residual_ema * (motors - self.ema_motor)
            action[:self.m.nu] = self.ema_motor
        t = self.clock()
        native_phase = self.phase
        gap = cap_floor_clearance(self.m, self.d, self.rig.tips[1], self.rig.floor)
        if (self.distance_mm and self.start_carry is None and self.params.policy_carry_at_s <= t <= .52
                and self.caps[1] < 5. and gap > .002 and self.shoes[1] >= 20.):
            self.start_carry = t
            self.carry_origin = self.geometry.points(self.d)[1, :2]
        phase = self.step_phase = self.stage(t)
        authority_active = bool(self.carry_authority and self.hold_met and phase == "carry"
                                and self.caps[1] < 5. and gap > .002 and self.shoes[1] >= 20.)
        if authority_active and np.any(extra):
            self.carry_delta = self.carry_authority * np.clip(extra.astype(np.float64), -1., 1.)
        # Inspect the complete 12 ms tick, including contacts between policy observations.
        sample = [float("inf"), False]
        if ((self.distance_mm and phase == "carry")
                or (self.native_gate and 0. <= t < self.window and native_phase in ("lift", "hold"))):
            callback = mujoco.get_mjcb_control()

            def measure(model, data):
                if callback is not None:
                    callback(model, data)
                sample[0] = min(sample[0], cap_floor_clearance(model, data, self.rig.tips[1], self.rig.floor))
                sample[1] |= any({c.geom1, c.geom2} == {self.rig.tips[1], self.rig.floor} for c in data.contact)

            mujoco.set_mjcb_control(measure)
            try:
                obs, reward, done, truncated, info = super().step(action)
            finally:
                mujoco.set_mjcb_control(callback)
        else:
            obs, reward, done, truncated, info = super().step(action)
        min_gap = min(sample[0], info["clearance_mm"] / 1000.)
        scuff = bool(sample[1])
        cap, shoe = self.caps[1], self.shoes[1]
        good = self.seated_sample(cap, shoe, min_gap, scuff)
        bridge = cap < 5. and min_gap > .002 and not scuff
        if self.native_gate and 0. <= t < self.window and native_phase in ("lift", "hold"):
            if good:
                self.inplace_ticks += 1
                self.inplace_dips = 0
            elif self.inplace_ticks and bridge and not self.inplace_dips:
                self.inplace_dips = 1
            else:
                self.inplace_ticks = self.inplace_dips = 0
            self.best_inplace_ticks = max(self.best_inplace_ticks, self.inplace_ticks)
        if self.distance_mm and phase == "carry":
            self.carry_ticks += 1
            self.good_ticks += int(good)
            self.scuff_ticks += int(scuff)
            self.loaded_carry_ticks += int(cap >= 5.)
            self.min_carry_gap = min(self.min_carry_gap, min_gap)
            self.dip_ticks = 0 if good else self.dip_ticks + 1
            self.max_dip = max(self.max_dip, self.dip_ticks)

        points = self.geometry.points(self.d)
        displacement = points[1, :2] - self.anchors[1, :2]
        error = float(np.linalg.norm(points[1, :2] - self.goal))
        score_error = placement_error(displacement, self.placement_band) if self.strict_step else error
        if self.landing_error is None and cap > 20. and (
            (not self.native_gate and phase in ("place", "transfer")) or
            (self.native_gate and self.best_inplace_ticks and self.phase in ("place", "recovery"))
        ):
            self.landing_error = error
            self.landing_displacement = displacement.copy()
            self.reach_landing_at = t
        tilt = float(np.degrees(np.arccos(np.clip(self.d.xmat[self.rig.body, 8], -1., 1.))))
        self.consecutive_lean = self.consecutive_lean + 1 if tilt > 8. else 0
        transfer = self.phase in ("place", "recovery") if self.native_gate else phase == "transfer"
        stable = (transfer and min(self.caps) > 20. and min(self.shoes) >= 20. and tilt < 15.
                  and np.linalg.norm(self.d.qvel[3:6]) < 1.)
        self.stable_ticks = self.stable_ticks + 1 if stable else 0
        self.best_stable_ticks = max(self.best_stable_ticks, self.stable_ticks)
        info.update(distance_mm=self.distance_mm, step_phase=phase, forward_m=float(displacement[0]),
                    lateral_m=float(displacement[1]),
                    torso_actual_tilt_deg=tilt)
        if self.carry_authority:
            info["carry_authority_active"] = authority_active
        if self.zero_shaping and self.strength < 1.:
            reward += self.shape_inplace(info, tilt, stable, score_error, transfer, done)
        if self.distance_mm:
            carry_terms = self.step_reward(raw_action, info, t, phase, tilt, good, cap, shoe, min_gap, scuff,
                                           score_error, points, done)
            if self.strength < 1.:
                legacy_weight = 1. - self.strength
                carry_terms = {name: self.strength * value for name, value in carry_terms.items()}
                terms = {name: legacy_weight * value for name, value in info["reward_components"].items()}
                # The native and carry scores both have a fall penalty; mix their contributions.
                for name, value in carry_terms.items():
                    terms[name] = terms.get(name, 0.) + value
                reward = sum(terms.values())
            else:
                terms = carry_terms
                reward = sum(terms.values())
            for name, value in terms.items():
                self.step_sums[name] = self.step_sums.get(name, 0.) + value
            info.update(reward_components=terms, reward_sums=self.step_sums.copy())
        if self.action_rate_all or self.torso_rate:
            reward += self.smoothing_reward(raw_action, info)
        if self.reach_reward and self.distance_mm:
            reward += self.forward_reach_reward(t, phase, float(displacement[0]), bridge, shoe, done, info)
        if self.strict_step:
            overshoot_cost = self.terminal_overshoot(displacement, done or truncated)
            info["reward_components"]["overshoot"] = overshoot_cost
            info["reward_sums"]["overshoot"] = overshoot_cost
            reward += overshoot_cost
        if done or truncated:
            base_pass = info["target_replanted"]
            clean_carry = (self.carry_ticks >= ceil(self.params.carry_s / self.period - 1e-9)
                           and self.good_ticks >= self.carry_ticks - (self.carry_ticks // 2)
                           and self.max_dip <= 1 and self.min_carry_gap > .002
                           and not self.scuff_ticks and not self.loaded_carry_ticks)
            zero_carry = base_pass and self.best_inplace_ticks >= ceil(ZERO_CARRY_S / self.period - 1e-9)
            tol = max(.015, .50 * self.distance if self.distance < .030 else 0.)
            landing_ok = self.landing_displacement is not None and (
                self.landing_score_error() <= 1e-12 if self.strict_step else self.landing_error <= tol)
            final_ok = score_error <= (1e-12 if self.strict_step else tol)
            qualified = ((zero_carry if self.native_gate else clean_carry) and not info["fell"]
                         and landing_ok and final_ok
                         and self.best_stable_ticks >= ceil(STABLE_S / self.period))
            info.update(step_success=bool(qualified), step_replanted=self.landing_error is not None,
                        legacy_target_replanted=bool(base_pass), step_landing_error_m=self.landing_error,
                        step_final_error_m=error, stable_loaded_s=self.best_stable_ticks * self.period,
                        step_scuff_ticks=self.scuff_ticks, step_max_dip_ticks=self.max_dip,
                        step_loaded_carry_ticks=self.loaded_carry_ticks,
                        step_min_gap_m=self.min_carry_gap if self.carry_ticks else None,
                        strict_inplace_hold_s=self.best_inplace_ticks * self.period,
                        step_good_ticks=self.good_ticks, step_carry_ticks=self.carry_ticks,
                        step_landing_position_ok=bool(landing_ok), step_final_position_ok=bool(final_ok),
                        landing_forward_m=(None if self.landing_displacement is None
                                           else float(self.landing_displacement[0])),
                        landing_lateral_m=(None if self.landing_displacement is None
                                           else float(self.landing_displacement[1])))
        return obs, reward, done, truncated, info

    def landing_score_error(self):
        return (placement_error(self.landing_displacement, self.placement_band) if self.strict_step
                else self.landing_error)

    def terminal_overshoot(self, displacement, terminal):
        if not terminal:
            return 0.
        forward = float(displacement[0])
        if self.landing_displacement is not None:
            forward = max(forward, float(self.landing_displacement[0]))
        excess = max(0., forward - self.placement_band[1])
        return -.75 * self.nominal_landing_bonus() * (excess / .050) ** 2

    def nominal_landing_bonus(self):
        return 8. * self.strength + (1.5 * (1. - self.strength) if self.zero_shaping else 0.)

    def forward_reach_reward(self, t, phase, forward, airborne, shoe, terminal, info):
        early_stance = self.reach_landing_at is not None and t - self.reach_landing_at < STABLE_S
        advancing = self.reach_landing_at is None and phase in ("carry", "place")
        lower, upper = self.placement_band[:2]
        weight = self.reach_reward * self.nominal_landing_bonus()
        potential = weight * float(np.clip(forward / lower, 0., 1.)) if (advancing or early_stance) and not terminal else 0.
        speed_bonus = 0.
        if (advancing and phase == "carry" and airborne and shoe >= 20. and not terminal
                and self.previous_forward < lower and forward <= upper):
            reach_s = .25
            speed_ratio = (forward - self.previous_forward) / self.period / (self.distance / reach_s)
            speed_bonus = .1 * weight * (self.period / reach_s) * max(0., 1. - abs(speed_ratio - 1.))
        terms = {"forward_reach": GAMMA * potential - self.reach_potential, "forward_speed": speed_bonus}
        self.reach_potential = potential
        self.previous_forward = forward
        for name, value in terms.items():
            self.step_sums[name] = self.step_sums.get(name, 0.) + value
            info["reward_sums"][name] = self.step_sums[name]
        info["reward_components"].update(terms)
        return sum(terms.values())

    def smoothing_reward(self, raw_action, info):
        terms = {}
        if self.action_rate_all:
            raw = np.clip(np.asarray(raw_action, dtype=np.float64), -1., 1.)
            delta = np.zeros_like(raw) if self.previous_raw_action is None else raw - self.previous_raw_action
            terms["action_rate"] = -self.action_rate_all * float(np.mean(delta ** 2))
            self.previous_raw_action = raw
        if self.torso_rate:
            angular = self.d.cvel[self.rig.body, :3]
            terms["torso_rate"] = -self.torso_rate * min(16., float(angular @ angular))
        for name, value in terms.items():
            self.smoothing_sums[name] = self.smoothing_sums.get(name, 0.) + value
        info["reward_components"].update(terms)
        info["reward_sums"].update(self.smoothing_sums)
        return sum(terms.values())

    def shape_inplace(self, info, tilt, stable, error, transfer, done):
        # Compatibility replay retains the native reward. Training can improve the new landing criteria.
        terms = {
            "step_grounded": .025 if transfer and stable and error <= (1e-12 if self.strict_step else .015) else 0.,
            "step_upright": -.018 * np.clip((tilt - 8.) / 12., 0., 2.) if self.consecutive_lean >= 3 else 0.,
            "step_placement": 1.5 * np.exp(-max(error, self.landing_score_error()) / .015)
            if done and not info["fell"] and self.landing_error is not None else 0.,
        }
        terms = {name: float(value) for name, value in terms.items()}
        for name, value in terms.items():
            self.inplace_sums[name] = self.inplace_sums.get(name, 0.) + value
        info["reward_components"].update(terms)
        info["reward_sums"].update(self.inplace_sums)
        return sum(terms.values())

    def step_reward(self, action, info, t, phase, tilt, good, cap, shoe, gap, scuff, error, points, done):
        active = 0. <= t and (self.start_carry is None and t <= .52 or phase in ("carry", "place"))
        advance = phase in ("carry", "place")
        seated_advance = advance and shoe >= 20. and gap > .002
        placement = .06 * np.exp(-error / .035) if seated_advance else 0.
        if self.strict_step:
            potential = .20 * np.exp(-error / .035) if seated_advance and not done else 0.
            placement = GAMMA * potential - self.placement_potential
            self.placement_potential = potential
        action = np.clip(action, -1., 1.)
        terms = {
            "unload": .045 * (1. - np.clip(cap / 220., 0., 1.)) if active else 0.,
            "transfer": .025 * np.clip((self.caps[0] - self.caps[1]) / 500., 0., 1.) if active else 0.,
            "clear": .055 * np.clip(gap / .006, 0., 1.) if active and cap < 5. else 0.,
            "scuff": -.14 if phase == "carry" and scuff else 0.,
            "seated": .10 * good - .06 * np.clip((max(20. - shoe, 0.) + .35 * max(shoe - 40., 0.)) / 20., 0., 2.)
            if active and gap > 0. else 0.,
            "placement": placement,
            "tilt": -.020 * np.clip((tilt - 8.) / 12., 0., 2.) if self.consecutive_lean >= 3 else 0.,
            "action_rate": -.010 * np.mean((action - self.previous_step_action) ** 2)
            if not self.action_rate_all and (active or phase == "transfer") else 0.,
            "fall": -15. if info["fell"] else 0.,
            "landing": 0.,
            "ready": 0.,
        }
        if done and not info["fell"] and self.landing_error is not None:
            landing = 8. * np.exp(-max(error, self.landing_score_error()) / .020)
            support = min(1., self.best_stable_ticks * self.period / STABLE_S)
            _, cp, _, pelvis = self.geometry.readiness(self.ready_q, points, 1)
            ready = 1. - np.mean(np.clip([(cp - .025) / .050, (tilt - 6.) / 12., (pelvis - .020) / .05], 0., 1.))
            terms["landing"] = landing * support
            terms["ready"] = .25 * landing * support * ready
        self.previous_step_action = action
        return {key: float(value) for key, value in terms.items()}
