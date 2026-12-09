"""Screen and validate seat supervisors with the frozen v8i oracle actor."""

import argparse
import json
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np

from lift_task_v8 import LiftTaskV8, policy_digest
from lift_v7_rules import INITIAL_GOAL, TEST_SEEDS, VALIDATION_SEEDS
from lift_v8g import COORDINATES, checkpoint_metadata, oracle_env
from seat_supervisor import right_shoe_geometry


HARD_SEEDS = (2717, 2785)
NEAR_TWIN = 2766
ABORT_CONFIGS = tuple(dict(force_N=force, ticks=ticks, response="abort")
                      for force, ticks in product((5., 8., 10., 12.), (2, 3)))
GOVERNOR_CONFIGS = (
    *(dict(force_N=force, scale=scale, response="governor") for force, scale in product((20., 30., 40.), (0., .5))),
    *(dict(force_N=40., scale=scale, response="governor", separating_mm_per_s=100.) for scale in (0., .5)),
    *(dict(force_N=40., scale=scale, response="governor", onset_peak_N=4.) for scale in (0., .5)),
)
SWEEPS = {"abort": ABORT_CONFIGS, "governor": GOVERNOR_CONFIGS}


def make_eval_env(bias_profile, config=None, replicas=None):
    from lift_env import LiftEvalEnvV8

    class ReplicaEval(LiftEvalEnvV8):
        def reset(self, **kwargs):
            obs, info = super().reset(**kwargs)
            if not self.idle and self.episode_seed in replicas:
                from dagger_v8f import jitter_reset

                self.task.reset(np.random.default_rng(replicas[self.episode_seed]))
                obs = jitter_reset(self.task, np.random.default_rng(self.episode_seed))
                self.last_obs = obs
            return obs, info

    task_options = {}
    if config is not None:
        if config["response"] == "abort":
            task_options.update(seat_abort_force_N=config["force_N"], seat_abort_ticks=config["ticks"])
        else:
            task_options.update(pull_governor_force_N=config["force_N"], pull_governor_scale=config["scale"],
                                pull_governor_separating_mm_per_s=config.get("separating_mm_per_s"),
                                pull_governor_peak_N=config.get("onset_peak_N"))
    return oracle_env(ReplicaEval if replicas else LiftEvalEnvV8, bias_profile=bias_profile,
                      shoe_gap_ticks=1, **task_options)


def screen_seeds(bias_profile, replicas_per_seed):
    task = LiftTaskV8(bias_profile=bias_profile, shoe_gap_ticks=1)
    features = {}
    for seed in VALIDATION_SEEDS:
        task.reset(np.random.default_rng(seed))
        features[seed] = (task.peak_tick - task.peak, task.lift_height * 1000.)
    picked = list(HARD_SEEDS)
    for anchor in HARD_SEEDS:
        jitter, height = features[anchor]
        nearest = sorted((seed for seed in VALIDATION_SEEDS if seed not in picked),
                         key=lambda s: ((features[s][0] - jitter)**2 + (features[s][1] - height)**2, s))
        picked.extend(nearest[:10])
    replicas = {1_997_000_000 + i * replicas_per_seed + j: seed
                for i, seed in enumerate(HARD_SEEDS) for j in range(replicas_per_seed)}
    assert set(replicas).isdisjoint((*VALIDATION_SEEDS, *TEST_SEEDS))
    return picked, replicas, {seed: features[seed] for seed in picked}


def geometry_probe(model, bias_profile):
    env = make_eval_env(bias_profile)
    traces = {}
    try:
        for seed in (*HARD_SEEDS, NEAR_TWIN):
            env.assign_cases([seed], INITIAL_GOAL)
            obs, _ = env.reset()
            task = env.task
            _, previous_gap = right_shoe_geometry(task)
            rows = []
            while True:
                obs, _, done, truncated, info = env.step(model.predict(obs, deterministic=True)[0])
                xyz, gap = right_shoe_geometry(task)
                if task.phase != "approach":
                    rows.append({"tick": task.k, "phase": task.phase, "shoe_N": float(task.shoes[1]),
                                 "cap_N": float(task.caps[1]), "shoe_in_pad_mm": xyz.tolist(), "sole_gap_mm": gap,
                                 "pull_N": float(task.pull_force),
                                 "separating_mm_per_s": (gap - previous_gap) / task.period,
                                 "pad_half_width_mm": 1000. * float(task.m.geom_size[task.rig.pads[1], 1])})
                previous_gap = gap
                if done or truncated:
                    break
            traces[seed] = {"fell": info["fell"], "full": info["target_replanted"], "trace": rows}
    finally:
        env.close()
    return traces


def compare(reference, candidate):
    before = {r["seed"]: r for r in reference["cases"]}
    after = {r["seed"]: r for r in candidate["cases"]}
    triggers = sorted(seed for seed, row in after.items() if row.get("supervisor_triggered", False))
    return {"triggers": triggers,
            "false_triggers": [seed for seed in triggers if before[seed]["target_replanted"]],
            "rescued_falls": sorted(seed for seed, row in before.items() if row["fell"] and not after[seed]["fell"]),
            "new_falls": sorted(seed for seed, row in before.items() if not row["fell"] and after[seed]["fell"]),
            "remaining_hard_falls": [seed for seed in HARD_SEEDS if seed in after and after[seed]["fell"]]}


def passing(comparison, result):
    return (set(HARD_SEEDS).issubset(comparison["rescued_falls"]) and not comparison["new_falls"]
            and result["successes"] >= 96)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("screen", "validate"))
    parser.add_argument("--response", choices=SWEEPS, default="abort")
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--bias-profile", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--screen-report", type=Path)
    parser.add_argument("--replicas-per-seed", type=int, default=12)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if (args.out.exists() or not 1 <= args.workers <= 120 or args.replicas_per_seed < 1
            or (args.stage == "validate") != (args.screen_report is not None)):
        parser.error("use a new output, 1–120 workers, positive replicas and a screen report for validation only")
    oracle = checkpoint_metadata(args.policy)
    bias_sha = policy_digest(args.bias_profile)
    if not oracle or oracle["coordinates"] != COORDINATES or oracle["bias_sha256"] != bias_sha:
        parser.error("expected an oracle-coordinate policy that matches the bias profile")
    provenance = {"policy_sha256": policy_digest(args.policy), "bias_sha256": bias_sha, "shoe_gap_ticks": 1}
    configs = SWEEPS[args.response]
    if args.screen_report:
        screen = json.loads(args.screen_report.read_text(encoding="utf-8"))
        if (screen["provenance"] != provenance or screen.get("response", "abort") != args.response
                or len(screen["shortlist"]) != 3 or any(config not in configs for config in screen["shortlist"])):
            parser.error("screen report must contain three matching configs for this response, frozen policy and bias")

    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv

    from lift_v7_train import evaluate_parallel
    from smoke import save
    from sweep_action_noise import PairedNoise

    torch.set_num_threads(1)
    model = PPO.load(args.policy, device="cpu")
    model.policy.set_training_mode(False)

    def evaluate(config, seeds, sigmas, replicas=None):
        factory = partial(make_eval_env, args.bias_profile, config, replicas)
        pool = SubprocVecEnv([factory] * args.workers, start_method="spawn")
        scores = []
        try:
            for sigma in sigmas:
                noise = PairedNoise(seeds, args.workers, sigma) if sigma else None
                result = evaluate_parallel(model, pool, seeds, INITIAL_GOAL, action_noise=noise)
                scores.append({"sigma": sigma, **result})
                print(f"{config or 'baseline'} σ {sigma:g}: "
                      f"{result['successes']}/{result['replants']}/{result['falls']} full/replants/falls", flush=True)
        finally:
            pool.close()
        return scores

    output = {"provenance": provenance, "stage": args.stage, "response": args.response}
    if args.stage == "screen":
        output["geometry_probe"] = geometry_probe(model, args.bias_profile)
        seeds, replicas, features = screen_seeds(args.bias_profile, args.replicas_per_seed)
        panel = seeds + list(replicas)
        baseline, = evaluate(None, panel, (0.,), replicas)
        rows = []
        for config in configs:
            score, = evaluate(config, panel, (0.,), replicas)
            rows.append({"config": config, "result": score, **compare(baseline, score)})
        rows.sort(key=lambda row: (len(row["remaining_hard_falls"]), len(row["new_falls"]),
                                   row["result"]["falls"], -row["result"]["successes"], len(row["false_triggers"])))
        output.update(neighbor_features=features, replicas=replicas, baseline=baseline, trials=rows,
                      shortlist=[row["config"] for row in rows[:3]])
    else:
        sigmas = (0., .05)
        baseline = evaluate(None, VALIDATION_SEEDS, sigmas)
        rows = []
        for config in screen["shortlist"]:
            results = evaluate(config, VALIDATION_SEEDS, sigmas)
            cases = [{**compare(before, after), "result": after} for before, after in zip(baseline, results)]
            rows.append({"config": config, "cases": cases, "passed": passing(cases[0], results[0])})
        winners = [row for row in rows if row["passed"]]
        winner = max(winners, key=lambda row: (row["cases"][0]["result"]["successes"],
                     -row["cases"][0]["result"]["falls"], -len(row["cases"][0]["false_triggers"]),
                     row["cases"][1]["result"]["successes"]), default=None)
        output.update(baseline=baseline, trials=rows, winner=winner["config"] if winner else None)
        if winner:
            output["winner_test"] = evaluate(winner["config"], TEST_SEEDS, sigmas)
        print(f"Validation winner: {output['winner']}", flush=True)
    save(args.out, output)


if __name__ == "__main__":
    main()
