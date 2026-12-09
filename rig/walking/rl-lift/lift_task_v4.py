"""Target-conditioned right-pole hold and replant."""

from operator import index

import numpy as np

from lift_task_v3 import LiftTaskV3


MIN_HOLD_S = .10
START_HOLD_S = .15
MAX_HOLD_S = .30
STEP_HOLD_S = .02
EVAL_SEEDS = tuple(range(701, 737))
GAMMA = .99


class HoldCurriculum:
    def __init__(self):
        self.target = START_HOLD_S
        self.low_evals = 0

    def update(self, qualified, falls):
        rate = qualified / len(EVAL_SEEDS)
        if rate >= .80 and falls == 0:
            self.target = round(min(MAX_HOLD_S, self.target + STEP_HOLD_S), 2)
        self.low_evals = self.low_evals + 1 if rate < .60 else 0
        if self.low_evals == 2:
            self.target = round(max(MIN_HOLD_S, self.target - STEP_HOLD_S), 2)
            self.low_evals = 0
        return self.target


class LiftTaskV4(LiftTaskV3):
    place_deadline = .84
    timeout_grace = .10
    hold_tolerance = .02

    def __init__(self, shoe_gap_ticks=0):
        self.shoe_gap_ticks = index(shoe_gap_ticks)
        if self.shoe_gap_ticks < 0:
            raise ValueError("shoe_gap_ticks must be a nonnegative integer")
        super().__init__()
        self.window = 1.20
        self.next_hold_s = START_HOLD_S
        self.sample_above_goal = True
        self.observation_shape = (self.observation_shape[0] + 2,)

    def reset(self, rng, options=None):
        self.hold_start = None
        self.seated_hold_ticks = self.best_hold_ticks = self.shoe_dip_ticks = 0
        self.hold_at_replant = None
        self.target_replanted = False
        self.ready_potential = 0.
        self.place_anchor = None
        base = self.next_hold_s
        if ((options or {}).get("randomize", True) and self.sample_above_goal
                and base < MAX_HOLD_S and rng.random() < .20):
            self.next_hold_s = round(min(MAX_HOLD_S, base + STEP_HOLD_S), 2)
        try:
            return super().reset(rng, options)
        finally:
            self.next_hold_s = base

    def observation(self):
        # Keep every v3 feature at its original index for the warm start.
        window_t = (self.k - self.peak_tick + self.peak) * self.period - (1. + self.pull_start)
        ticks = self.best_hold_ticks if self.place_reached else self.seated_hold_ticks
        hold_left = max(0., self.hold_s - ticks * self.period)
        action_left = np.clip((self.window - window_t) / self.window, 0., 1.)
        return np.r_[super().observation(), hold_left / MAX_HOLD_S, action_left].astype(np.float32)

    def phase_rewards(self, window_t, clearance, good, fell):
        cap, shoe = self.caps[1], self.shoes[1]
        airborne = cap < 5. and clearance > 0.
        down = cap > 10.
        if self.phase == "approach" and window_t >= 0.:
            self.phase = "lift"
            self.place_anchor = self.d.geom_xpos[self.rig.tips[1], :2].copy()

        lifting = self.phase in ("lift", "hold")
        if lifting:
            self.air_ticks = self.air_ticks + 1 if airborne else 0
            if airborne and good:
                self.seated_hold_ticks += 1
                self.shoe_dip_ticks = 0
            elif (self.seated_hold_ticks and self.shoe_dip_ticks < self.shoe_gap_ticks and airborne and not fell
                  and 0. <= window_t < self.window and self.hold_eligible()):
                self.shoe_dip_ticks += 1  # only the shoe band failed: bridge it, count no time
            else:
                self.seated_hold_ticks = self.shoe_dip_ticks = 0
            self.best_hold_ticks = max(self.best_hold_ticks, self.seated_hold_ticks)
            if self.air_ticks >= 2 and not self.lifted:
                self.phase = "hold"
                self.hold_reached = self.lifted = True
                self.hold_start = max(0., window_t - self.period)
            self.hold_met |= self.lifted and self.best_hold_ticks >= self.hold_ticks

        potential = np.clip(cap / 20., 0., 1.) - np.clip(clearance / .012, 0., 1.)
        if lifting and (self.hold_met or (self.lifted and down) or window_t >= self.place_deadline):
            self.phase = "place"
            self.place_reached = True
            self.previous_place_potential = potential
        if self.phase == "place" and window_t >= self.window:
            self.phase = "recovery"
            self.recovery_reached = True

        reward_air = self.air_reward(lifting, airborne, good, clearance, fell)
        place = self.phase == "place"
        placement = .6 * (potential - self.previous_place_potential) if place and self.lifted else 0.
        self.previous_place_potential = potential
        self.seat_ticks = self.seat_ticks + 1 if (
            (place or self.phase == "recovery") and self.lifted and down and shoe >= 20.
        ) else 0
        if self.seat_ticks >= self.place_ticks and not self.place_qualified:
            self.place_qualified = True
            self.hold_at_replant = self.best_hold_ticks * self.period
        self.ground_ticks = self.ground_ticks + 1 if down and self.caps[0] > 10. else 0

        terminal = self.k >= self.end_tick and not fell
        replanted = terminal and self.place_qualified and self.ground_ticks >= self.place_ticks
        ratio = min(1., (self.hold_at_replant or 0.) / self.hold_s)
        self.target_replanted = bool(replanted and
                                     self.hold_at_replant >= self.hold_s - self.hold_tolerance - 1e-9)
        overdue = window_t >= (self.hold_start or 0.) + self.hold_s + self.timeout_grace - 1e-9
        return {
            "approach": .025 * (1. - np.clip(cap / 330., 0., 1.)) if self.phase == "approach" else 0.,
            "hold_proximity": .12 * np.exp(-cap / 60.) if reward_air else 0.,
            "hold_tick": .35 * float(good and airborne) if reward_air else 0.,
            "air_overrun": -.04 if overdue and airborne else 0.,
            "place_progress": placement,
            "replant": (15. if self.target_replanted else 15. * ratio) if replanted else 0.,
            "early_place": -2. * (1. - ratio) if replanted and not self.target_replanted else 0.,
            "cap_up_timeout": -8. if terminal and overdue and not down else 0.,
        }, replanted

    def air_reward(self, lifting, airborne, good, clearance, fell):
        reward_air = lifting and self.air_reward_ticks < self.need and not fell
        if reward_air and airborne:
            self.air_reward_ticks += 1
        return reward_air

    def ready_alignment(self, offset, clearance):
        return np.exp(-offset / .035 - max(0., clearance) / .025)

    def shape_rewards(self, terms, force, clearance, speeds, fell):
        shoe = self.shoes[1]
        potential = 0.
        if self.phase == "hold" and not fell and self.k < self.end_tick:
            cap_xy = self.d.geom_xpos[self.rig.tips[1], :2]
            offset = np.linalg.norm(cap_xy - self.place_anchor)
            seated = np.clip(1. - abs(shoe - 30.) / 15., 0., 1.)
            quiet = np.exp(-speeds[1] / .05)
            aligned = self.ready_alignment(offset, clearance)
            moderate_pull = 1. - np.clip(max(0., force - 45.) / 35., 0., 1.)
            potential = float(.30 * seated * quiet * aligned * moderate_pull)
        terms["replant_ready"] = GAMMA * potential - self.ready_potential
        self.ready_potential = potential
        terms.pop("place_shoe_high")
        unloading = np.clip((self.previous_shoe - shoe) / 20., 0., 1.)
        terms["pull_unloads_shoe"] = (
            .06 * min(force / 10., 1.) * unloading * np.exp(-speeds[1] / .05)
            if self.phase in ("lift", "hold") and self.caps[1] < 5. and clearance > 0. and shoe >= 20.
            else 0.
        )

    def add_phase_info(self, info):
        info.update(hold_time_at_replant_s=self.hold_at_replant,
                    target_replanted=self.target_replanted, is_success=self.target_replanted)
