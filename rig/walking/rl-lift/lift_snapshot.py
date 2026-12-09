"""Lift snapshot interface for branching and optional snapshot resets."""

import pickle
from copy import deepcopy
from dataclasses import dataclass

import numpy as np


class MuJoCoState:
    """Copy all CPU MjData including derived arrays used before the next mj_step."""

    @staticmethod
    def capture(task):
        # In-process training data only. MuJoCo's MjData reduction is not a file interchange format.
        return pickle.dumps(task.d, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def restore(task, state):
        import mujoco

        mujoco.mj_copyData(task.d, task.m, pickle.loads(state))


@dataclass
class LiftSnapshot:
    physics: object
    fields: dict
    rng: dict
    task_type: str


class LiftState:
    # Model, data and shared orbit/reference objects stay attached to the destination environment.
    static = frozenset(("m", "d", "rig", "ctx", "reference", "orbit"))

    def __init__(self, physics=None):
        self.physics = physics if physics is not None else MuJoCoState()

    def capture(self, task, rng):
        fields = {name: value for name, value in vars(task).items() if name not in self.static}
        return LiftSnapshot(self.physics.capture(task), deepcopy(fields), deepcopy(rng.bit_generator.state),
                            type(task).__qualname__)

    def restore(self, task, rng, snapshot):
        if type(task).__qualname__ != snapshot.task_type:
            raise ValueError("lift snapshot requires a matching task and model")
        # Snapshots created before the setting was added use the original strict rule.
        if snapshot.fields.get("shoe_gap_ticks", 0) != getattr(task, "shoe_gap_ticks", 0):
            raise ValueError("lift snapshot uses a different shoe gap rule")
        if snapshot.fields.get("reference_profile") != getattr(task, "reference_profile", None):
            raise ValueError("lift snapshot uses a different lift reference profile")
        self.physics.restore(task, snapshot.physics)
        for name in tuple(vars(task)):
            if name not in self.static and name != "shoe_gap_ticks" and name not in snapshot.fields:
                delattr(task, name)
        vars(task).update(deepcopy(snapshot.fields))
        rng.bit_generator.state = deepcopy(snapshot.rng)
        return task.observation()


def at_event(task, event):
    if event == "lift-onset":
        return task.phase == "lift"
    if event == "mid-hold":
        return task.phase == "hold" and task.seated_hold_ticks >= max(1, (task.hold_ticks + 1) // 2)
    raise ValueError(f"unknown snapshot event {event}")


def snapshot_reset_env(env, snapshots, state=None):
    """Wrap a PPO training env with random starts from a trusted in-memory snapshot bank."""
    import gymnasium as gym

    bank = tuple(snapshots)
    if not bank:
        raise ValueError("supply at least one matching lift snapshot")
    state = state if state is not None else LiftState()

    class SnapshotReset(gym.Wrapper):
        sampler = None

        def reset(self, *, seed=None, options=None):
            if seed is not None or self.sampler is None:
                self.sampler = np.random.default_rng(seed)
            _, info = self.env.reset(seed=seed, options=options)
            snapshot = bank[int(self.sampler.integers(len(bank)))]
            obs = state.restore(self.env.task, self.env.np_random, snapshot)
            return obs, {**info, "snapshot_start_tick": self.env.task.k}

    return SnapshotReset(env)


def restore_check():
    """Check a saved branch against the original v8 continuation on CPU."""
    import argparse
    from pathlib import Path

    import mujoco

    from lift_task_v8 import LiftTaskV8

    parser = argparse.ArgumentParser(description=restore_check.__doc__)
    parser.add_argument("--bias-profile", type=Path, required=True)
    parser.add_argument("--event", choices=("lift-onset", "mid-hold"), default="lift-onset")
    parser.add_argument("--policy", type=Path, help="optional v8 checkpoint to drive the approach")
    parser.add_argument("--hold-goal", type=float, default=.15)
    parser.add_argument("--seed", type=int, default=1000000033)
    parser.add_argument("--attempts", type=int, default=12)
    parser.add_argument("--replay-ticks", type=int, default=180)
    args = parser.parse_args()
    if min(args.attempts, args.replay_ticks) < 1 or args.seed < 0 or not 0. < args.hold_goal <= .30:
        parser.error("invalid seed, attempt count, replay length or hold goal")
    source = LiftTaskV8(bias_profile=args.bias_profile)
    target = LiftTaskV8(bias_profile=args.bias_profile)

    if args.policy:
        import torch
        from stable_baselines3 import PPO

        torch.set_num_threads(1)
        policy = PPO.load(args.policy, device="cpu")
        if policy.observation_space.shape != source.observation_shape or policy.action_space.shape != source.action_shape:
            parser.error("restore-check prefix policy must use the v8 observation and action spaces")

        def command(obs):
            return policy.predict(obs, deterministic=True)[0]
    else:
        def command(obs):
            return np.zeros(source.action_shape, dtype=np.float32)

    state = LiftState()
    snapshot = None
    source.set_hold_goal(args.hold_goal)
    for seed in range(args.seed, args.seed + args.attempts):
        rng = np.random.default_rng(seed)
        obs, _ = source.reset(rng)
        for _ in range(source.end_tick):
            obs, _, terminal, timeout, _ = source.step(command(obs))
            if terminal or timeout:
                break
            if at_event(source, args.event):
                snapshot = state.capture(source, rng)
                break
        if snapshot is not None:
            break
    if snapshot is None:
        raise SystemExit(f"No prefix reached {args.event} in {args.attempts} seeds. Supply a v8 --policy for mid-hold.")
    other_rng = np.random.default_rng(0)
    target.reset(other_rng)
    restored = state.restore(target, other_rng, snapshot)
    np.testing.assert_array_equal(restored.view(np.uint8), obs.view(np.uint8))
    np.testing.assert_array_equal(rng.random(16), other_rng.random(16))
    tick = source.k
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    before = np.empty(mujoco.mj_stateSize(source.m, spec))
    after = np.empty_like(before)
    for replayed in range(1, args.replay_ticks + 1):
        action = command(obs)
        obs, reward, terminal, timeout, info = source.step(action)
        actual = target.step(action)
        np.testing.assert_array_equal(actual[0].view(np.uint8), obs.view(np.uint8))
        assert actual[1:] == (reward, terminal, timeout, info)
        mujoco.mj_getState(source.m, source.d, before, spec)
        mujoco.mj_getState(target.m, target.d, after, spec)
        np.testing.assert_array_equal(before.view(np.uint8), after.view(np.uint8))
        if terminal or timeout:
            break
    print(f"{args.event}, seed {seed}, snapshot tick {tick}: {replayed} replayed ticks matched bit-for-bit")


if __name__ == "__main__":
    restore_check()
