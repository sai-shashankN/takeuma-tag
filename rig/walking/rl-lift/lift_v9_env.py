"""Worker factories for the v9 frozen-policy experiments."""

from hashlib import sha256

import mujoco
import numpy as np

from lift_v8g import oracle_env
from lift_v8kb import reset_replica


def evaluation_env(bias, reference=None, replicas=None, authority=False, trace_state=False, onset_jitter=False):
    from lift_env import LiftEnvV8, LiftEvalQueue

    class ControlledEnv(LiftEnvV8):
        def step(self, action):
            if authority:
                return self.task.step_authority(action)
            return super().step(action)

    class Eval(LiftEvalQueue, ControlledEnv):
        def set_reference(self, selected):
            self.task.set_reference_profile(selected)

        def reset(self, **kwargs):
            obs, info = super().reset(**kwargs)
            self.onset_perturbed = False
            if not self.idle and replicas and self.episode_seed in replicas:
                self.last_obs, _ = reset_replica(self.task, self.episode_seed, replicas[self.episode_seed],
                                                 self.task.next_hold_s)
                obs = self.last_obs
            return obs, info

        def step(self, action):
            was_idle = self.idle
            obs, reward, done, truncated, info = super().step(action)
            if (onset_jitter and not was_idle and not (done or truncated) and not self.onset_perturbed
                    and self.episode_seed in replicas and self.task.phase == "lift"):
                from dagger_v8f import jitter_reset

                self.onset_perturbed = True
                prior_forces = self.task.force_history[:-1].copy()
                jitter_reset(self.task, np.random.default_rng([9, self.episode_seed]))
                self.task.force_history[:-1] = prior_forces
                self.last_obs = obs = self.task.observation()
            if trace_state and not was_idle:
                task = self.task
                sig = mujoco.mjtState.mjSTATE_INTEGRATION
                state = np.empty(mujoco.mj_stateSize(task.m, sig))
                mujoco.mj_getState(task.m, task.d, state, sig)
                info["physics_sha256"] = sha256(state.tobytes()).hexdigest()
            return obs, reward, done, truncated, info

    kwargs = dict(bias_profile=bias, shoe_gap_ticks=1, reference_profile=reference)
    return Eval(**kwargs) if authority else oracle_env(Eval, **kwargs)
