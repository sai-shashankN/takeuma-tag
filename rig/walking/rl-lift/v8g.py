"""Reconstruct the round-2 DAgger diagnostic and gate the exact v6 warm start."""

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np

from lift_v8g import (COORDINATES, GATE_REFERENCES, MEAN_CAP, SATURATION_FLOOR, error_rows, gate_case, oracle_env,
                     squash_saturation)
from lift_task_v8 import policy_digest, require_nominal_feedback, verify_policy


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def diagnostic(args):
    import torch
    from stable_baselines3 import PPO

    from dagger_v8f import collect_round
    from lift_env import LiftEnvV8
    from lift_gaussian import gaussian_mean
    from lift_v7_rules import INITIAL_GOAL
    from smoke import save

    config = read(args.dagger_dir / "config.json")
    if (config["student_sha256"] != policy_digest(args.initial_student)
            or config["bc_provenance"]["teacher_sha256"] != policy_digest(args.teacher)
            or config["bc_provenance"]["bias_sha256"] != policy_digest(args.bias_profile)):
        raise ValueError("the provided artifacts do not match the DAgger run")
    torch.set_num_threads(1)
    teacher = PPO.load(args.teacher, device="cpu")
    round2 = PPO.load(args.dagger_dir / "round-02.zip", device="cpu")
    for model in (teacher, round2):
        model.policy.set_training_mode(False)
    env = LiftEnvV8(pull_tau_ms=0, bias_profile=args.bias_profile)
    env.set_hold_goal(INITIAL_GOAL)
    blocks = []
    try:
        for i, path in enumerate((args.initial_student, args.dagger_dir / "round-01.zip")):
            collector = PPO.load(path, device="cpu")
            collector.policy.set_training_mode(False)
            data, teacher_ticks = collect_round(teacher, collector, env, config["train_seeds_by_round"][i],
                                                config["betas"][i])
            recorded = read(args.dagger_dir / f"round-{i + 1:02d}.json")
            if (teacher_ticks != recorded["teacher_ticks"]
                    or len(data["obs"]) != recorded["teacher_ticks"] + recorded["student_ticks"]):
                raise RuntimeError(f"round {i + 1} reconstruction diverged from the recorded tick counts")
            blocks.append(data)
        names = [env.task.m.actuator(i).name for i in range(env.task.m.nu)] + ["hand_pull"]
    finally:
        env.close()
    width = teacher.observation_space.shape[0]
    data = {key: np.concatenate([block[key] for block in blocks]) for key in blocks[0]}

    def means(model, observations):
        return np.concatenate([gaussian_mean(model, observations[i:i + 1024])
                               for i in range(0, len(observations), 1024)])

    rows, mask = error_rows(names, data["target"], means(round2, data["obs"]),
                            means(teacher, data["obs"][:, :width]), data["active"])
    report = {"teacher_sha256": policy_digest(args.teacher), "bias_sha256": policy_digest(args.bias_profile),
              "round2_sha256": policy_digest(args.dagger_dir / "round-02.zip"), "ticks": len(data["obs"]),
              "active_ticks": int(data["active"].sum()), "compression_mask": mask, "saturation_floor": SATURATION_FLOOR,
              "eligible_joint_sse_share": sum(row["raw_weighted_sse_share"] for row, yes in zip(rows, mask) if yes),
              "rows": rows}
    save(args.out, report)
    if args.journal:
        lines = ["", "### v8g round-2 BC error diagnostic", "",
                 f"Reconstructed {report['ticks']:,} ticks. Eligible joints account for "
                 f"{report['eligible_joint_sse_share']:.1%} of weighted raw squared error.", "",
                 "| Action | v6 saturated in window | BC raw MSE | BC clipped MSE | Share of raw SSE |",
                 "|---|---:|---:|---:|---:|"]
        for row in sorted(rows, key=lambda row: -row["raw_weighted_sse_share"]):
            lines.append(f"| {row['action']} | {row['v6_saturated_active_fraction']:.1%} | "
                         f"{row['raw_weighted_mse']:.5f} | {row['bounded_weighted_mse']:.5f} | "
                         f"{row['raw_weighted_sse_share']:.1%} |")
        with args.journal.open("a", encoding="utf-8") as stream:
            stream.write("\n".join(lines) + "\n")
    print(f"Eligible joint share of weighted BC error: {report['eligible_joint_sse_share']:.1%}", flush=True)


def gate(args):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv

    from lift_env import LiftEvalEnvV6, LiftEvalEnvV8
    from lift_gaussian import gaussian_mean
    from lift_v7_rules import INITIAL_GOAL, VALIDATION_SEEDS
    from lift_v7_train import evaluate_parallel
    from lift_v8g_policy import CappedMean, LiftV8GPolicy
    from smoke import save
    from sweep_action_noise import PairedNoise

    report = read(args.diagnostic)
    metadata = {"coordinates": COORDINATES, "teacher_sha256": policy_digest(args.teacher),
                "bias_sha256": policy_digest(args.bias_profile), "compression_mask": report["compression_mask"],
                "mean_cap": MEAN_CAP}
    if any(metadata[key] != report[key] for key in ("teacher_sha256", "bias_sha256")):
        raise ValueError("diagnostic report belongs to a different teacher or bias profile")
    torch.set_num_threads(1)
    linear = torch.nn.Linear(1, 3, bias=False)
    with torch.no_grad():
        linear.weight.copy_(torch.tensor([[4.], [-4.], [.2]]))
    cap_probe = CappedMean(linear, [True, True, False], MEAN_CAP)
    capped = cap_probe(torch.ones((1, 1)))
    torch.testing.assert_close(capped, torch.tensor([[MEAN_CAP, -MEAN_CAP, .2]]))
    capped.sum().backward()
    torch.testing.assert_close(cap_probe.weight.grad, torch.ones_like(cap_probe.weight))
    teacher = PPO.load(args.teacher, device="cpu")
    teacher.policy.set_training_mode(False)
    width = teacher.observation_space.shape[0]
    print(f"Capping {sum(metadata['compression_mask'])} actuator means at ±{MEAN_CAP:g}", flush=True)
    factory = partial(oracle_env, LiftEvalEnvV8, bias_profile=args.bias_profile, shoe_gap_ticks=args.shoe_gap_ticks)
    pool = SubprocVecEnv([factory] * args.workers, start_method="spawn")
    reference = None
    try:
        candidate = PPO(LiftV8GPolicy, pool, device="cpu", seed=33, n_steps=2, batch_size=2,
                        policy_kwargs={**teacher.policy_kwargs, "compression_mask": metadata["compression_mask"],
                                       "mean_cap": metadata["mean_cap"], "teacher_width": width})
        state = candidate.policy.state_dict()
        from lift_v8e_training import actor_key

        for key, value in teacher.policy.state_dict().items():
            if not actor_key(key):
                continue
            destination = state[key]
            if destination.shape == value.shape:
                state[key] = value
            elif (value.ndim == 2 and destination.shape[0] == value.shape[0]
                  and destination.shape[1] == value.shape[1] + 4):
                padded = torch.zeros_like(destination)
                padded[:, :value.shape[1]] = value
                state[key] = padded
            else:
                raise ValueError(f"cannot copy v6 actor parameter {key}")
        candidate.policy.load_state_dict(state)
        with torch.no_grad():
            candidate.policy.log_std.fill_(np.log(.05))
        candidate.policy.set_training_mode(False)
        sample = np.random.default_rng(31).normal(size=(64, width + 4)).astype(np.float32)
        original = gaussian_mean(teacher, np.ascontiguousarray(sample[:, :width]))
        expected = squash_saturation(original, metadata["compression_mask"])
        np.testing.assert_array_equal(gaussian_mean(candidate, sample), expected)
        reference_factory = partial(LiftEvalEnvV6, shoe_gap_ticks=args.shoe_gap_ticks)
        reference = SubprocVecEnv([reference_factory] * args.workers, start_method="spawn")
        comparisons = []
        for sigma in (0., .05):
            def assess(model, env):
                noise = PairedNoise(VALIDATION_SEEDS, args.workers, sigma) if sigma else None
                return evaluate_parallel(model, env, VALIDATION_SEEDS, INITIAL_GOAL, track_raw=True,
                                         action_noise=noise, per_action_saturation=True)

            before, after = assess(teacher, reference), assess(candidate, pool)
            passed = gate_case(sigma, before, after, args.shoe_gap_ticks)
            comparisons.append({"sigma": sigma, "v6": before, "v8g": after, "passed": passed})
            print(f"sigma {sigma:.2f}: v6 {before['successes']}/{before['falls']} full/falls, "
                  f"v8g {after['successes']}/{after['falls']}, "
                  f"v8g saturated raw means {after['raw_motor_outside_fraction']:.1%}", flush=True)
        passed = all(case["passed"] for case in comparisons)
        candidate.v8g_oracle = metadata
        candidate.save(args.checkpoint)
        save(args.out, {"passed": passed, "checkpoint_sha256": policy_digest(args.checkpoint), "oracle": metadata,
                        "shoe_gap_ticks": args.shoe_gap_ticks,
                        "validation_seeds": VALIDATION_SEEDS, "comparisons": comparisons})
        if not passed:
            raise SystemExit("v8g zero-shot gate failed; PPO remains gated")
    finally:
        if reference is not None:
            reference.close()
        pool.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    diag = modes.add_parser("diagnose")
    diag.add_argument("--dagger-dir", type=Path, required=True)
    diag.add_argument("--initial-student", type=Path, required=True)
    diag.add_argument("--journal", type=Path)
    zero = modes.add_parser("gate")
    zero.add_argument("--diagnostic", type=Path, required=True)
    zero.add_argument("--checkpoint", type=Path, required=True)
    zero.add_argument("--workers", type=int, default=12)
    zero.add_argument("--shoe-gap-ticks", type=int, choices=GATE_REFERENCES, default=0)
    for mode in (diag, zero):
        mode.add_argument("--teacher", type=Path, required=True)
        mode.add_argument("--bias-profile", type=Path, required=True)
        mode.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or (args.mode == "gate" and (
            args.checkpoint.exists() or args.checkpoint.suffix != ".zip" or not 1 <= args.workers <= 120)):
        parser.error("provide unused output paths, a .zip checkpoint and 1–120 workers")
    require_nominal_feedback()
    verify_policy(args.bias_profile, args.teacher)
    (diagnostic if args.mode == "diagnose" else gate)(args)


if __name__ == "__main__":
    main()
