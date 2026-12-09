"""Version 2 of the right-pole lift task, independent of Gymnasium."""

from copy import copy
from dataclasses import dataclass

import mujoco
import numpy as np

import grip
from lift_task import LiftTask


class ReferenceProvider:
    """An orbit's matched pose, velocity, control, warm start and gains."""

    def __init__(self, orbit, peak, ticks):
        self.orbit = orbit
        self.peak = peak
        self.ticks = ticks

    def index(self, ticks_from_peak):
        return (self.peak + ticks_from_peak) % self.ticks


@dataclass(frozen=True)
class TerrainPreset:
    # None preserves the approved hard floor. Future presets can override floor parameters.
    solref: tuple | None = None
    solimp: tuple | None = None
    friction: tuple | None = None
    cop_band: tuple = (.115, .145)
    slip_scale: float = .001
    effort_weight: float = .005

    def configure_floor(self, model, floor):
        for name in ("solref", "solimp", "friction"):
            value = getattr(self, name)
            if value is not None:
                getattr(model, f"geom_{name}")[floor] = value


HARD_GROUND = TerrainPreset()


class LiftTaskV2(LiftTask):
    history_ticks = 8
    active_recovery = .5

    def __init__(self, terrain=HARD_GROUND, reference=None):
        super().__init__()
        self.terrain = terrain
        if any(getattr(terrain, name) is not None for name in ("solref", "solimp", "friction")):
            self.m = self.rig.model = copy(self.m)
            terrain.configure_floor(self.m, self.rig.floor)
            grip.attach(self.rig)
            self.d = self.rig.data = mujoco.MjData(self.m)
        # Additional amplitudes/periods require matched periodic gains and equilibrated orbit data.
        self.reference = reference or ReferenceProvider(self.orbit, self.ctx["peak"], self.ctx["L"])
        self.orbit = self.reference.orbit
        self.action_shape = (self.m.nu + 1,)
        self.residual_limit = np.array([
            .25 if any(joint in self.m.actuator(a).name for joint in ("hip", "knee", "ankle")) else .15
            for a in range(self.m.nu)
        ])
        # v1 features (-2 height action/filter, +2 fixed height/replant streak), absolute state,
        # phase progress, contact flags and eight samples of all four contact forces.
        self.observation_shape = (
            self.observation_shape[0] + self.m.nq + self.m.nv + 3 + 4 + 4 * self.history_ticks,
        )

    @property
    def orbit_index(self):
        return self.reference.index(self.k - self.peak_tick)

    def reset(self, rng, options=None):
        randomize = (options or {}).get("randomize", True)
        self.lift_height = rng.uniform(0., .010) if randomize else self.baseline[8] / 1000.
        self.rewards = {}
        self.pull_sum = 0.
        self.pull_ticks = 0
        self.force_history = np.zeros((self.history_ticks, 4))
        _, info = super().reset(rng, options)
        self.force_history[:] = np.r_[self.caps, self.shoes]
        return self.observation(), info

    def observation(self):
        i = self.orbit_index
        d = self.d
        phase = 2. * np.pi * i / self.reference.ticks
        mujoco.mj_differentiatePos(self.m, self.err, 1., self.orbit["qpos"][i], d.qpos)
        forces = np.r_[self.caps, self.shoes]
        window_t = (self.k - self.peak_tick + self.peak) * self.period - (1. + self.pull_start)
        progress = np.clip(np.array([window_t + 1. + self.pull_start, window_t,
                                     window_t - self.window]) /
                           [1. + self.pull_start, self.window, self.recovery], 0., 1.)
        obs = np.r_[self.err * 10., d.qvel - self.orbit["qvel"][i],
                    np.sin(phase), np.cos(phase), forces / 330., self.cop * 10.,
                    self.k / self.end_tick, min(1., self.streak / self.need),
                    self.action_history(), self.filtered[0], self.lift_height / .010,
                    min(1., self.replanted / self.settle_ticks),
                    d.qpos, d.qvel, progress, forces > [5., 5., 1., 1.],
                    self.force_history.ravel() / 330.]
        return np.clip(obs, -20., 20.).astype(np.float32)

    def action_history(self):
        return self.previous

    def critic_context(self):
        """Optional privileged context for a future asymmetric critic."""
        m, floor = self.m, self.rig.floor
        return np.r_[m.geom_solref[floor], m.geom_solimp[floor], m.geom_friction[floor]]

    def commands(self, a, window_t, level, rate):
        active_end = self.window + self.active_recovery
        envelope = np.clip(min(window_t / .12, (active_end - window_t) / .12), 0., 1.)
        self.filtered[0] += self.period / (.04 + self.period) * (a[-1] - self.filtered[0])
        baseline = level * self.baseline[3]
        pull = self.filtered[0]
        force = baseline + envelope * pull * (80. - baseline if pull >= 0. else baseline)
        residual = envelope * a[:-1]
        return (force, self.lift_height * level, self.lift_height * rate / .001,
                self.residual_limit * residual, np.r_[residual, force / 80.])

    def score(self, window_t, current, force, slip, good, fell, replant):
        lifting = 0. <= window_t < self.window
        recovering = self.window <= window_t < self.window + self.active_recovery
        active = lifting or recovering
        self.force_history[:-1] = self.force_history[1:]
        self.force_history[-1] = np.r_[self.caps, self.shoes]
        if active:
            self.pull_sum += abs(force)
            self.pull_ticks += 1
        lo, hi = self.terrain.cop_band
        cop_distance = abs(self.cop - np.clip(self.cop, lo, hi))
        motor_action = current[:-1]
        torque = self.d.qfrc_actuator[self.ctx["dofs"]]
        terms = {
            "approach": .025 * (1. - np.clip(self.caps[1] / 330., 0., 1.)) if window_t < 0. else 0.,
            "hold_proximity": .12 * np.exp(-self.caps[1] / 60.) if lifting else 0.,
            "hold_tick": float(good),
            "hold_300ms": 6. if self.streak == self.need else 0.,
            "shoe_low": -.25 * max(0., (20. - self.shoes[1]) / 20.) if active else 0.,
            "shoe_high": -.08 * np.clip((self.shoes[1] - 40.) / 60., 0., 2.) if lifting else 0.,
            "stance_cop": -.08 * min(3., cop_distance / .03) if active else 0.,
            "slip": -.08 * min(3., slip / self.terrain.slip_scale),
            "residual": -.02 * np.mean(motor_action ** 2),
            "residual_slew": -.03 * np.mean((motor_action - self.previous[:-1]) ** 2),
            "pull_over_45N": -.03 * (max(0., abs(force) - 45.) / 35.) ** 2,
            "effort": -self.terrain.effort_weight * np.sum(torque ** 2) / (self.m.nu * 50. ** 2),
            "replant": 4. if replant else 0.,
            "fall": -15. if fell else 0.,
        }
        terms = {name: float(value) for name, value in terms.items()}
        for name, value in terms.items():
            self.rewards[name] = self.rewards.get(name, 0.) + value
        info = {"reward_components": terms, "reward_sums": self.rewards.copy(),
                "mean_abs_pull_N": self.pull_sum / max(1, self.pull_ticks),
                "fixed_lift_mm": 1000. * self.lift_height}
        return sum(terms.values()), info
