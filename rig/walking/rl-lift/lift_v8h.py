"""v8h: PPO with a mix of full starts and snapshot starts (lift onset / mid-hold) from a frozen v8g pool.

The snapshot checks are asserted:
- the pool is generated once from the FROZEN v8g policy, saved to disk with checkpoint/bias/mujoco tags, never regenerated;
- pool seeds are disjoint from the validation and test seeds;
- restore is complete (physics + all task state + RNG) and the restored observation equals the saved one;
- the episode keeps its goal/phase/timers; a snapshot whose hold goal differs from the current goal is not used.

Pool:   python lift_v8h.py pool --policy v8g-exact.zip --bias-profile lift-bias-v8-raw.json --out snapshot-pool-v8h.pkl
Check:  python lift_v8h.py check --pool snapshot-pool-v8h.pkl --bias-profile lift-bias-v8-raw.json
"""

import argparse
import hashlib
import pickle
from pathlib import Path

import numpy as np

from lift_snapshot import LiftState, at_event

EVENTS = ("lift-onset", "mid-hold")
POOL_SEED_START = 1_999_000_000  # inside the training range, far from validation (2701-2820) and test seeds
DEFAULT_MIX = (.5, .25, .25)     # full, lift-onset, mid-hold


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_pool(path):
    with open(path, "rb") as handle:
        pool = pickle.load(handle)
    import mujoco
    if pool["mujoco"] != mujoco.__version__:
        raise ValueError(f"snapshot pool built with mujoco {pool['mujoco']}, running {mujoco.__version__}: rebuild it")
    return pool


def snapshot_mix_class(env_type, pool_path, mix=DEFAULT_MIX):
    """Training env class whose resets are full starts or restores from the frozen pool, in the given proportions.
    Returns a class (so lift_v8g.oracle_env can subclass it); the pool is loaded once per worker process."""
    pool = load_pool(pool_path)
    banks = {event: pool["snapshots"][event] for event in EVENTS}
    kinds = ("full",) + EVENTS
    probs = np.asarray(mix, dtype=float)
    if len(probs) != 3 or probs.min() < 0 or not np.isclose(probs.sum(), 1.):
        raise ValueError("mix must be three non-negative weights summing to 1 (full, lift-onset, mid-hold)")
    state = LiftState()

    class SnapshotMixEnv(env_type):
        start_type = "full"

        def reset(self, *, seed=None, options=None):
            obs, info = super().reset(seed=seed, options=options)
            kind = kinds[int(self.np_random.choice(3, p=probs))]
            self.start_type = "full"
            if kind != "full" and banks[kind]:
                entry = banks[kind][int(self.np_random.integers(len(banks[kind])))]
                # The snapshot carries its own goal; use it only if it equals the current curriculum goal.
                if np.isclose(entry["hold_s"], self.task.next_hold_s):
                    # The task uses its RNG only at reset, so a scratch generator keeps this worker's own
                    # sampling stream (seed choice, start choice) independent of the snapshot.
                    obs = state.restore(self.task, np.random.default_rng(0), entry["snapshot"])
                    np.testing.assert_array_equal(obs, entry["obs"])
                    self.episode_seed = entry["seed"]
                    self.start_type = kind
            info = {**info, "start_type": self.start_type}
            return obs, info

        def step(self, action):
            obs, reward, done, truncated, info = super().step(action)
            if done or truncated:
                info["start_type"] = self.start_type
            return obs, reward, done, truncated, info

    return SnapshotMixEnv


def make_snapshot_oracle_env(pool_path, mix, **kwargs):
    """Subprocess factory: v8 env + snapshot-mix resets + v8g oracle action mapping."""
    from lift_env import LiftEnvV8
    from lift_v8g import oracle_env

    return oracle_env(snapshot_mix_class(LiftEnvV8, pool_path, mix), **kwargs)


def build_pool(args):
    import mujoco
    import torch
    from stable_baselines3 import PPO

    from lift_env import LiftEnvV8
    from lift_v7_rules import TEST_SEEDS, VALIDATION_SEEDS
    from lift_v8g import oracle_env

    torch.set_num_threads(1)
    policy = PPO.load(args.policy, device="cpu")
    env = oracle_env(LiftEnvV8, bias_profile=args.bias_profile)
    env.set_hold_goal(args.hold_goal)
    state = LiftState()
    banks = {event: [] for event in EVENTS}
    reached = {event: 0 for event in EVENTS}
    noise_rng = np.random.default_rng(7)
    seeds = list(range(POOL_SEED_START, POOL_SEED_START + args.episodes))
    assert not set(seeds) & (set(VALIDATION_SEEDS) | set(TEST_SEEDS)), "pool seeds overlap validation/test"
    for n, seed in enumerate(seeds):
        noisy = n % 2 == 1  # half the prefixes with sigma-0.05 noise for state diversity
        rng = np.random.default_rng(seed)
        obs, _ = env.task.reset(rng), None
        obs = obs[0] if isinstance(obs, tuple) else obs
        pending = list(EVENTS)
        for _ in range(env.task.end_tick):
            event = next((e for e in pending if at_event(env.task, e)), None)
            if event and not np.isclose(env.task.hold_s, args.hold_goal):
                break  # this episode drew an above-goal hold; keep only base-goal snapshots
            if event:
                banks[event].append({"seed": seed, "noisy": noisy, "hold_s": env.task.hold_s, "tick": env.task.k,
                                     "obs": np.array(obs, copy=True), "snapshot": state.capture(env.task, rng)})
                reached[event] += 1
                pending.remove(event)
                if not pending:
                    break
            action = policy.predict(obs, deterministic=True)[0]
            if noisy:
                action = action + noise_rng.normal(0., .05, action.shape).astype(np.float32)
            obs, _, terminal, timeout, _ = env.step(action)
            if terminal or timeout:
                break
    pool = {"policy": str(args.policy), "policy_sha256": digest(args.policy),
            "bias_profile": str(args.bias_profile), "bias_sha256": digest(args.bias_profile),
            "mujoco": mujoco.__version__, "hold_goal_s": args.hold_goal, "seeds": seeds,
            "reached": reached, "snapshots": banks}
    with open(args.out, "wb") as handle:
        pickle.dump(pool, handle, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"{args.episodes} prefixes: lift-onset reached {reached['lift-onset']}, "
          f"mid-hold reached {reached['mid-hold']} -> {args.out}")


def check(args):
    """Restore every pooled snapshot into a fresh env and assert the observation matches; replay a few bit-exact."""
    import mujoco

    from lift_env import LiftEnvV8
    from lift_v8g import oracle_env

    pool = load_pool(args.pool)
    if pool["bias_sha256"] != digest(args.bias_profile):
        raise SystemExit("pool was built with a different bias profile")
    env = oracle_env(LiftEnvV8, bias_profile=args.bias_profile)
    twin = oracle_env(LiftEnvV8, bias_profile=args.bias_profile)
    state = LiftState()
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    count = 0
    for event in EVENTS:
        for i, entry in enumerate(pool["snapshots"][event]):
            env.reset(seed=123)
            obs = state.restore(env.task, np.random.default_rng(0), entry["snapshot"])
            np.testing.assert_array_equal(obs, entry["obs"])
            count += 1
            if i < 3:  # two independent restores must step identically under the same actions
                twin.reset(seed=456)
                state.restore(twin.task, np.random.default_rng(0), entry["snapshot"])
                act_rng = np.random.default_rng(i)
                a = np.empty(mujoco.mj_stateSize(env.task.m, spec))
                b = np.empty_like(a)
                for _ in range(60):
                    action = act_rng.uniform(-1, 1, env.action_space.shape).astype(np.float32)
                    r1 = env.step(action)
                    r2 = twin.step(action)
                    np.testing.assert_array_equal(r1[0], r2[0])
                    mujoco.mj_getState(env.task.m, env.task.d, a, spec)
                    mujoco.mj_getState(twin.task.m, twin.task.d, b, spec)
                    np.testing.assert_array_equal(a, b)
                    if r1[2] or r1[3]:
                        break
    print(f"restore check passed: {count} snapshots (obs exact), 6 replays bit-exact; reached {pool['reached']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("pool")
    p.add_argument("--policy", type=Path, required=True)
    p.add_argument("--bias-profile", type=Path, required=True)
    p.add_argument("--episodes", type=int, default=240)
    p.add_argument("--hold-goal", type=float, default=.15)
    p.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("check")
    c.add_argument("--pool", type=Path, required=True)
    c.add_argument("--bias-profile", type=Path, required=True)
    args = parser.parse_args()
    (build_pool if args.mode == "pool" else check)(args)


if __name__ == "__main__":
    main()
