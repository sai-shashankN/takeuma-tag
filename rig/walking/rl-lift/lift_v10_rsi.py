"""Build and verify trusted local reference-state banks for lift v10."""

import argparse
import json
import pickle
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import mujoco
import numpy as np

from lift_reference_v9 import resolve_goal_dwell
from lift_snapshot import LiftState
from lift_task_v8 import policy_digest
from lift_v10 import GOALS, LiftTaskV10
from lift_v7_rules import TEST_SEEDS, TRAIN_SEED_MAX, TRAIN_SEED_MIN, VALIDATION_SEEDS
from lift_v8g import oracle_action


SEED_START = 1_995_000_000
PHASES = ("approach", "lift", "hold")


def physics_identity():
    rig = Path(__file__).resolve().parents[2]
    return {
        "schema": 1, "mujoco": mujoco.__version__, "shoe_gap_ticks": 1,
        "model_sha256": policy_digest(rig / "takeuma_standing.xml"),
        "mount_sha256": policy_digest(rig / "standing_reset.py"),
        "reference": resolve_goal_dwell(None, True),
    }


def training_seeds(seeds):
    return (bool(seeds) and len(set(seeds)) == len(seeds)
            and all(TRAIN_SEED_MIN <= seed < TRAIN_SEED_MAX for seed in seeds)
            and set(seeds).isdisjoint(VALIDATION_SEEDS + TEST_SEEDS))


class ReferenceState(LiftState):
    # Reference tables and policy-coordinate metadata come from the destination task.
    static = LiftState.static | {"baseline", "nominal_reference", "shift_table", "residual_limit",
                                "bias_by_tick", "centre_by_tick", "legacy_centre_by_tick", "action_bias_shift",
                                "legacy_linear_oracle", "hold_goal_bonus"}

    def capture(self, task, rng):
        snapshot = super().capture(task, rng)
        # The teacher acts through the oracle. The student uses direct v7 motor commands.
        # Preserve exactly what the teacher saw and use that executed command for the next slew cost.
        snapshot.fields["previous"] = task.action_history().copy()
        snapshot.fields["effective_motor_history"] = None
        return snapshot


def write_pool(path, policy_path, bias_path, seeds, stride, predict, goals=GOALS):
    if not training_seeds(seeds) or stride < 1:
        raise ValueError("pool needs distinct training seeds and a positive tick stride")
    task = LiftTaskV10(bias_profile=bias_path)
    state = ReferenceState()
    manifest = {"physics": physics_identity(), "policy_sha256": policy_digest(policy_path),
                "bias_sha256": policy_digest(bias_path), "seeds": list(seeds), "stride": stride, "banks": {}}
    with ZipFile(path, "x", compression=ZIP_DEFLATED, compresslevel=1) as archive:
        for goal in goals:
            task.set_hold_goal(goal)
            banks = {phase: [] for phase in PHASES}
            reached = {phase: 0 for phase in PHASES}
            for seed in seeds:
                rng = np.random.default_rng(seed)
                obs, _ = task.reset(rng)
                phase_onsets = {}
                while task.phase in PHASES:
                    phase = task.phase
                    if phase not in phase_onsets:
                        phase_onsets[phase] = task.k
                        reached[phase] += 1
                    if task.k and (task.k - phase_onsets[phase]) % stride == 0:
                        member = f"{goal:.2f}/{phase}/{seed}-{task.k}.pkl"
                        entry = {"goal": goal, "seed": seed, "tick": task.k, "phase": phase,
                                 "obs": obs.copy(), "snapshot": state.capture(task, rng)}
                        archive.writestr(member, pickle.dumps(entry, protocol=pickle.HIGHEST_PROTOCOL))
                        banks[phase].append(member)
                    obs, _, done, truncated, _ = task.step(oracle_action(task, predict(obs)))
                    if done or truncated:
                        break
            if any(not banks[phase] for phase in PHASES):
                raise RuntimeError(f"{goal:.2f} s bank lacks snapshots for one or more phases: {reached}")
            manifest["banks"][f"{goal:.2f}"] = {"phases": banks, "reached": reached}
            print(f"{goal:.2f} s | reached {reached} / {len(seeds)} | "
                  f"saved {sum(map(len, banks.values()))} states", flush=True)
        archive.writestr("manifest.json", json.dumps(manifest, indent=2))


class ReferencePool:
    def __init__(self, path, goals=GOALS):
        self.archive = ZipFile(path)
        try:
            self.manifest = json.loads(self.archive.read("manifest.json"))
            if self.manifest["physics"] != physics_identity() or not training_seeds(self.manifest["seeds"]):
                raise ValueError("pool must match the current MuJoCo, model, mount, reference and training split")
            self.seeds = set(self.manifest["seeds"])
            self.banks = {float(goal): bank["phases"] for goal, bank in self.manifest["banks"].items()}
            for goal in goals:
                bank = self.banks.get(goal, {})
                if any(not bank.get(phase) for phase in PHASES):
                    raise ValueError(f"pool missing a phase bank at goal {goal:.2f} s")
            self.state = ReferenceState()
        except BaseException:
            self.close()
            raise

    def close(self):
        self.archive.close()

    def restore(self, task, goal, phase, member, rng):
        # Use only an archive built locally by this tool, never an untrusted pickle.
        entry = pickle.loads(self.archive.read(member))
        if entry["goal"] != goal or entry["phase"] != phase or entry["seed"] not in self.seeds:
            raise ValueError(f"invalid snapshot metadata in {member}")
        obs = self.state.restore(task, rng, entry["snapshot"])
        if task.hold_s != goal or task.phase != phase or task.k != entry["tick"]:
            raise ValueError(f"wrong restored goal, phase or tick in {member}")
        np.testing.assert_array_equal(obs.view(np.uint8), entry["obs"].view(np.uint8))
        # Keep physics, hold progress and history. The new episode owns only its own return and hold reward credit.
        task.rewards = {}
        task.hold_place_credit = 0.
        task.pull_ticks = task.pull_sum = task.pull_slew_ticks = task.pull_slew_square_sum = 0.
        return obs, entry["seed"], phase

    def sample(self, task, goal, sampler):
        phase = PHASES[int(sampler.integers(len(PHASES)))]
        bank = self.banks[goal][phase]
        member = bank[int(sampler.integers(len(bank)))]
        # Keep worker sampling independent of the episode RNG restored with the physics state.
        return self.restore(task, goal, phase, member, np.random.default_rng(0))


def check_pool(path, policy_path, bias_path, goals=GOALS):
    pool = ReferencePool(path, goals=goals)
    try:
        if (pool.manifest["policy_sha256"] != policy_digest(policy_path)
                or pool.manifest["bias_sha256"] != policy_digest(bias_path)):
            raise ValueError("pool does not match the frozen teacher and bias files")
        task, twin = LiftTaskV10(), LiftTaskV10()
        rng, twin_rng = np.random.default_rng(43), np.random.default_rng(44)
        actions = np.random.default_rng(9)
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        a = np.empty(mujoco.mj_stateSize(task.m, spec))
        b = np.empty_like(a)
        count = replayed = 0
        for goal in goals:
            for phase, members in pool.banks[goal].items():
                for index, member in enumerate(members):
                    pool.restore(task, goal, phase, member, rng)
                    count += 1
                    if index:
                        continue
                    pool.restore(twin, goal, phase, member, twin_rng)
                    np.testing.assert_array_equal(rng.random(8), twin_rng.random(8))
                    for _ in range(24):
                        action = actions.uniform(-.25, .25, size=task.action_shape)
                        first, second = task.step(action), twin.step(action)
                        np.testing.assert_array_equal(first[0].view(np.uint8), second[0].view(np.uint8))
                        assert first[1:] == second[1:]
                        mujoco.mj_getState(task.m, task.d, a, spec)
                        mujoco.mj_getState(twin.m, twin.d, b, spec)
                        np.testing.assert_array_equal(a.view(np.uint8), b.view(np.uint8))
                        replayed += 1
                        if first[2] or first[3]:
                            break
        print(f"Checked {count} snapshot observations and {replayed} bit-exact continuation ticks", flush=True)
        return count, replayed
    finally:
        pool.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    build, check = (commands.add_parser(mode) for mode in ("build", "check"))
    build.add_argument("--out", type=Path, required=True)
    build.add_argument("--episodes", type=int, default=16, help="frozen teacher rollouts per goal")
    build.add_argument("--stride", type=int, default=6, help="control ticks between snapshots within each phase")
    check.add_argument("--pool", type=Path, required=True)
    for command in (build, check):
        command.add_argument("--policy", type=Path, required=True)
        command.add_argument("--bias-profile", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "check":
        check_pool(args.pool, args.policy, args.bias_profile)
        return
    if not 1 <= args.episodes <= TRAIN_SEED_MAX - SEED_START or args.stride < 1:
        parser.error("need a positive stride and a valid training episode count")
    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    teacher = PPO.load(args.policy, device="cpu")
    teacher.policy.set_training_mode(False)
    task = LiftTaskV10()
    if (teacher.observation_space.shape != task.observation_shape
            or teacher.action_space.shape != task.action_shape):
        parser.error("teacher spaces must match v10's oracle-coordinate source")
    seeds = range(SEED_START, SEED_START + args.episodes)
    write_pool(args.out, args.policy, args.bias_profile, seeds, args.stride,
               lambda obs: teacher.predict(obs, deterministic=True)[0])


if __name__ == "__main__":
    main()
