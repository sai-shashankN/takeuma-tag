"""Gymnasium interface for the v3.3 right-pole lift task."""

from collections import deque

import gymnasium as gym
import numpy as np

from lift_task import LiftTask
from lift_task_v2 import LiftTaskV2
from lift_task_v3 import LiftTaskV3
from lift_task_v4 import LiftTaskV4
from lift_task_v5 import LiftTaskV5
from lift_task_v6 import DEFAULT_TAU_MS, LiftTaskV6
from lift_task_v7 import LiftTaskV7
from lift_task_v8 import LiftTaskV8
from lift_v7_rules import sample_train_seed


class LiftEnv(gym.Env):
    metadata = {"render_modes": []}
    task_type = LiftTask

    def __init__(self, **task_options):
        super().__init__()
        self.task = self.task_type(**task_options)
        self.action_space = gym.spaces.Box(-1., 1., self.task.action_shape, dtype=np.float32)
        self.observation_space = gym.spaces.Box(-20., 20., self.task.observation_shape, dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return self.task.reset(self.np_random, options)

    def step(self, action):
        return self.task.step(action)


class LiftEnvV2(LiftEnv):
    task_type = LiftTaskV2


class LiftEnvV3(LiftEnv):
    task_type = LiftTaskV3

    def set_hold_goal(self, seconds):
        self.task.set_hold_goal(seconds)


class LiftEnvV4(LiftEnvV3):
    task_type = LiftTaskV4


class LiftEnvV5(LiftEnvV4):
    task_type = LiftTaskV5


class LiftEnvV6(LiftEnvV5):
    task_type = LiftTaskV6

    def __init__(self, pull_tau_ms=DEFAULT_TAU_MS, **task_options):
        super().__init__(pull_tau_ms=pull_tau_ms, **task_options)


class LiftEnvV7(LiftEnvV6):
    task_type = LiftTaskV7

    def __init__(self, pull_tau_ms=0, training_pool=False, **task_options):
        super().__init__(pull_tau_ms=pull_tau_ms, **task_options)
        self.training_pool = training_pool

    def set_pull_assist(self, extra_N):
        self.task.set_pull_assist(extra_N)

    def reset(self, *, seed=None, options=None):
        if not self.training_pool:
            return super().reset(seed=seed, options=options)
        gym.Env.reset(self, seed=seed)
        self.episode_seed = sample_train_seed(self.np_random)
        return self.task.reset(np.random.default_rng(self.episode_seed), options)

    def step(self, action):
        obs, reward, done, truncated, info = super().step(action)
        if self.training_pool and (done or truncated):
            info["episode_seed"] = self.episode_seed
        return obs, reward, done, truncated, info


class LiftEvalQueue:
    """An evaluation worker with a fixed queue and a cheap idle state."""

    def __init__(self, track_residual=False, **task_options):
        super().__init__(**task_options)
        self.seeds = deque()
        self.idle = True
        self.track_residual = track_residual
        self.last_obs = np.zeros(self.observation_space.shape, dtype=np.float32)

    def assign_cases(self, seeds, goal):
        self.seeds = deque(seeds)
        self.set_hold_goal(goal)

    def reset(self, *, seed=None, options=None):
        self.idle = not self.seeds
        if self.idle:
            return self.last_obs, {}
        self.episode_seed = self.seeds.popleft()
        self.residual_abs = self.residual_saturated = self.residual_samples = 0.
        self.last_obs, info = super().reset(seed=self.episode_seed, options=options)
        return self.last_obs, info

    def step(self, action):
        if self.idle:
            return self.last_obs, 0., False, False, {}
        if self.track_residual and self.task.phase in ("lift", "hold"):
            offset = self.task.k - self.task.peak_tick
            window_t = (offset + self.task.peak) * self.task.period - (1. + self.task.pull_start)
            if 0. <= window_t < self.task.window:
                commands = np.clip(np.abs(action[:-1]), 0., 1.)
                self.residual_abs += float(commands.sum())
                self.residual_saturated += int(np.count_nonzero(commands > .95))
                self.residual_samples += len(commands)
        self.last_obs, reward, done, truncated, info = super().step(action)
        if done or truncated:
            info["seed"] = self.episode_seed
            info.setdefault("clear_seated_hold_s", self.task.best_hold_ticks * self.task.period)
            if self.track_residual:
                info["mean_abs_residual_action"] = self.residual_abs / max(1., self.residual_samples)
                info["residual_saturation_fraction"] = self.residual_saturated / max(1., self.residual_samples)
        return self.last_obs, reward, done, truncated, info


class LiftEvalEnvV6(LiftEvalQueue, LiftEnvV6):
    pass


class LiftEvalEnvV7(LiftEvalQueue, LiftEnvV7):
    pass


class LiftEnvV8(LiftEnvV7):
    task_type = LiftTaskV8


class LiftEvalEnvV8(LiftEvalQueue, LiftEnvV8):
    pass
