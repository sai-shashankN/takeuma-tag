"""Build and check frozen pre-hold snapshot banks for v8k-B."""

import argparse
import json
import pickle
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import mujoco
import numpy as np

from dagger_v8f import POSITION_JITTER, VELOCITY_JITTER, jitter_reset
from lift_snapshot import LiftState
from lift_task_v8 import LiftTaskV8, policy_digest
from lift_v7_rules import TEST_SEEDS, VALIDATION_SEEDS, sample_train_seed
from lift_v8g import COORDINATES, checkpoint_metadata, oracle_action, oracle_env
from sweep_seat_abort import HARD_SEEDS


GOALS = (.15, .17, .19, .21, .23, .25, .27, .29, .30)
POOL_START = 1_996_000_000
EVAL_START = 1_996_100_000
HELD_OUT_PER_ANCHOR = 24
SHOE_GAP = 1


def replica_seeds(start, per_anchor):
    result = {start + i * per_anchor + j: base_seed for i, base_seed in enumerate(HARD_SEEDS)
              for j in range(per_anchor)}
    if not result.keys().isdisjoint((*VALIDATION_SEEDS, *TEST_SEEDS)):
        raise ValueError("replica IDs overlap the standard evaluation seeds")
    return result


def held_out_seeds():
    return replica_seeds(EVAL_START, HELD_OUT_PER_ANCHOR)


def provenance(policy, bias, reference_profile=None):
    rig = Path(__file__).resolve().parents[2]
    result = {"policy_sha256": policy_digest(policy), "bias_sha256": policy_digest(bias),
            "model_sha256": policy_digest(rig / "takeuma_standing.xml"),
            "mount_sha256": policy_digest(rig / "standing_reset.py"),
            "mujoco": mujoco.__version__, "shoe_gap_ticks": SHOE_GAP, "schema": 1,
            "position_jitter": POSITION_JITTER, "velocity_jitter": VELOCITY_JITTER}
    if reference_profile is not None:
        from lift_reference_v9 import reference_digest

        result["reference_sha256"] = reference_digest(reference_profile)
    return result


def reset_replica(task, seed, base_seed, goal):
    task.set_hold_goal(goal)
    task.reset(np.random.default_rng(base_seed))
    rng = np.random.default_rng(seed)
    return jitter_reset(task, rng), rng


def collect_snapshot(task, predict, state, seed, base_seed, goal):
    obs, _ = reset_replica(task, seed, base_seed, goal)
    observations, actions = [obs], []
    while task.phase != "hold":
        action = oracle_action(task, predict(obs))
        obs, _, done, truncated, _ = task.step(action)
        if done or truncated or task.phase in ("place", "recovery"):
            return None
        observations.append(obs)
        actions.append(action)
    onset = task.k
    lead = 3 + seed % 6
    tick = onset - lead
    if tick < 1:
        return None
    obs, rng = reset_replica(task, seed, base_seed, goal)
    for action in actions[:tick]:
        obs, _, done, truncated, _ = task.step(action)
        assert not (done or truncated)
    np.testing.assert_array_equal(obs.view(np.uint8), observations[tick].view(np.uint8))
    assert task.k == tick and task.hold_s == goal and task.phase in ("approach", "lift")
    return {"snapshot": state.capture(task, rng), "obs": obs, "onset_tick": onset,
            "tick": tick, "goal": goal, "seed": seed, "base_seed": base_seed}


def write_pool(path, policy, bias, per_anchor, predict, goals=GOALS, reference_profile=None):
    if not 1 <= per_anchor <= 1000:
        raise ValueError("use 1–1000 training replicas per anchor")
    replicas = replica_seeds(POOL_START, per_anchor)
    assert replicas.keys().isdisjoint(held_out_seeds())
    state = LiftState()
    task = LiftTaskV8(bias_profile=bias, shoe_gap_ticks=SHOE_GAP, reference_profile=reference_profile)
    index = {}
    with ZipFile(path, "x", compression=ZIP_DEFLATED, compresslevel=1) as archive:
        for goal in goals:
            bank = []
            for seed, base_seed in replicas.items():
                entry = collect_snapshot(task, predict, state, seed, base_seed, goal)
                if entry is not None:
                    member = f"{goal:.2f}/{seed}.pkl"
                    archive.writestr(member, pickle.dumps(entry, protocol=pickle.HIGHEST_PROTOCOL))
                    bank.append(member)
            if not bank:
                raise RuntimeError(f"no replicas reached hold at {goal:.2f} s")
            index[f"{goal:.2f}"] = bank
            print(f"{goal:.2f} s | captured {len(bank)}/{len(replicas)} replica prefixes", flush=True)
        archive.writestr("manifest.json", json.dumps({"provenance": provenance(policy, bias, reference_profile),
                         "training_replicas": replicas, "banks": index}, indent=2))


def load_manifest(path, policy, bias, reference_profile=None):
    # Load snapshot pickles only from an archive built locally by this experiment.
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
    if manifest["provenance"] != provenance(policy, bias, reference_profile):
        raise ValueError("pool checkpoint, bias, model, mount, reference or runtime does not match")
    supplied = {int(seed): parent for seed, parent in manifest["training_replicas"].items()}
    if supplied != replica_seeds(POOL_START, len(supplied) // len(HARD_SEEDS)):
        raise ValueError("unexpected training replica IDs or parent mapping")
    return manifest


def restore_member(task, state, archive, member, goal):
    entry = pickle.loads(archive.read(member))
    if entry["goal"] != goal or task.next_hold_s != goal or not 3 <= entry["onset_tick"] - entry["tick"] <= 8:
        raise ValueError("snapshot hold goal or pre-onset timing does not match")
    obs = state.restore(task, np.random.default_rng(0), entry["snapshot"])
    if task.hold_s != goal or task.k != entry["tick"] or task.phase not in ("approach", "lift"):
        raise ValueError("restored task has the wrong goal, tick or phase")
    np.testing.assert_array_equal(obs.view(np.uint8), entry["obs"].view(np.uint8))
    return obs, entry["seed"]


def check_pool(path, policy, bias, reference_profile=None):
    manifest = load_manifest(path, policy, bias, reference_profile)
    task, twin = (LiftTaskV8(bias_profile=bias, shoe_gap_ticks=SHOE_GAP, reference_profile=reference_profile)
                  for _ in range(2))
    state = LiftState()
    checked = ticks = 0
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    a = np.empty(mujoco.mj_stateSize(task.m, spec))
    b = np.empty_like(a)
    rng = np.random.default_rng(43)
    with ZipFile(path) as archive:
        for goal, members in manifest["banks"].items():
            goal = float(goal)
            task.set_hold_goal(goal)
            twin.set_hold_goal(goal)
            for i, member in enumerate(members):
                restore_member(task, state, archive, member, goal)
                checked += 1
                if i:
                    continue
                restore_member(twin, state, archive, member, goal)
                for _ in range(24):
                    action = rng.uniform(-1., 1., task.action_shape)
                    first = task.step(oracle_action(task, action))
                    second = twin.step(oracle_action(twin, action))
                    np.testing.assert_array_equal(first[0].view(np.uint8), second[0].view(np.uint8))
                    assert first[1:] == second[1:]
                    mujoco.mj_getState(task.m, task.d, a, spec)
                    mujoco.mj_getState(twin.m, twin.d, b, spec)
                    np.testing.assert_array_equal(a.view(np.uint8), b.view(np.uint8))
                    ticks += 1
                    if first[2] or first[3]:
                        break
    print(f"Checked {checked} snapshots and {ticks} bit-exact replay ticks")


def make_training_env(pool, manifest, mix, bias, reference_profile=None, authority=False):
    import gymnasium as gym

    from lift_env import LiftEnvV8

    state = LiftState()
    excluded = {int(seed) for seed in manifest["training_replicas"]} | set(held_out_seeds())
    banks = manifest["banks"]

    class HardMixEnv(LiftEnvV8):
        def reset(self, *, seed=None, options=None):
            gym.Env.reset(self, seed=seed)
            self.start_type = "hard" if self.np_random.random() < mix else "full"
            self.start_pending = True
            if self.start_type == "hard":
                goal = self.task.next_hold_s
                members = banks[f"{goal:.2f}"]
                member = members[self.np_random.integers(len(members))]
                with ZipFile(pool) as archive:
                    obs, self.episode_seed = restore_member(self.task, state, archive, member, goal)
                return obs, {"start_type": "hard"}
            self.episode_seed = sample_train_seed(self.np_random)
            while self.episode_seed in excluded:
                self.episode_seed = sample_train_seed(self.np_random)
            obs, info = self.task.reset(np.random.default_rng(self.episode_seed), options)
            return obs, {**info, "start_type": "full"}

        def step(self, action):
            result = self.task.step_authority(action) if authority else super().step(action)
            obs, reward, done, truncated, info = result
            info.update(start_type=self.start_type, start_pending=self.start_pending)
            self.start_pending = False
            if done or truncated:
                info["episode_seed"] = self.episode_seed
            return obs, reward, done, truncated, info

    options = dict(bias_profile=bias, shoe_gap_ticks=SHOE_GAP, reference_profile=reference_profile)
    return HardMixEnv(**options) if authority else oracle_env(HardMixEnv, **options)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    build = modes.add_parser("pool")
    build.add_argument("--out", type=Path, required=True)
    build.add_argument("--replicas-per-anchor", type=int, default=24)
    check = modes.add_parser("check")
    check.add_argument("--pool", type=Path, required=True)
    for mode in (build, check):
        mode.add_argument("--policy", type=Path, required=True)
        mode.add_argument("--bias-profile", type=Path, required=True)
        mode.add_argument("--reference-profile", type=Path)
        mode.add_argument("--goal-dwell", action="store_true", help="apply v9b dwell to this reference or the nominal one")
    args = parser.parse_args()
    from lift_reference_v9 import resolve_goal_dwell

    reference = resolve_goal_dwell(args.reference_profile, args.goal_dwell)
    if args.mode == "check":
        check_pool(args.pool, args.policy, args.bias_profile, reference)
        return
    metadata = checkpoint_metadata(args.policy)
    if (args.out.exists() or not metadata or metadata["coordinates"] != COORDINATES
            or metadata["bias_sha256"] != policy_digest(args.bias_profile)):
        parser.error("use an unused output path and the matching v8i oracle checkpoint")

    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    model = PPO.load(args.policy, device="cpu")
    model.policy.set_training_mode(False)
    write_pool(args.out, args.policy, args.bias_profile, args.replicas_per_anchor,
               lambda obs: model.predict(obs, deterministic=True)[0], reference_profile=reference)


if __name__ == "__main__":
    main()
