"""Search v9 lift-reference profiles with the v8i oracle actor frozen."""

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np

from lift_reference_v9 import BOUNDS, DWELL_BOUNDS, parameters_from_task, profile, read_profile
from lift_task_v8 import LiftTaskV8, policy_digest, window_time
from lift_v7_rules import TEST_SEEDS, TRAIN_SEED_MIN, TRAIN_SEED_MAX, VALIDATION_SEEDS
from lift_v8g import COORDINATES, checkpoint_metadata
from lift_v8kb import HARD_SEEDS, held_out_seeds, replica_seeds
from lift_v9_env import evaluation_env


GOALS = (.15, .17, .19, .23, .30)
DWELL_GOALS = (.15, .19, .23, .27, .30)
PROBE_SEEDS = (2701, 2706, 2734)


def search_panel():
    rng = np.random.default_rng(9903)
    full = (TRAIN_SEED_MIN + rng.choice(800_000_000, 12, replace=False)).tolist()
    replicas = replica_seeds(1_995_000_000, 6)
    seeds = full + list(replicas)
    assert all(TRAIN_SEED_MIN <= s < TRAIN_SEED_MAX for s in seeds)
    assert set(seeds).isdisjoint((*HARD_SEEDS, *VALIDATION_SEEDS, *TEST_SEEDS, *held_out_seeds()))
    return seeds, replicas


def score(result):
    hold = float(np.mean([case["clear_seated_hold_s"] for case in result["cases"]]))
    return -result["falls"], hold, result["replants"]


def passes(results, *, goal_dwell=False, minimum_short=None):
    base = results[0]
    longer = results[(DWELL_GOALS if goal_dwell else GOALS).index(.23)]
    if minimum_short is None:
        minimum_short = 90 if goal_dwell else 94
    return (base["successes"] >= minimum_short and base["falls"] <= 2
            and longer["wilson_lcb"] >= .60 and longer["falls"] <= 2)


def run_search(model, args, seed_profile=None):
    from stable_baselines3.common.vec_env import SubprocVecEnv

    from lift_v7_train import evaluate_parallel

    task = LiftTaskV8(bias_profile=args.bias_profile, shoe_gap_ticks=1)
    bounds = DWELL_BOUNDS if args.goal_dwell else BOUNDS
    fields = tuple(bounds)
    defaults = seed_profile["parameters"] if seed_profile else parameters_from_task(task)
    lo, hi = np.asarray(list(bounds.values())).T
    mean = (np.array([defaults[key] for key in fields]) - lo) / (hi - lo)
    std = np.full(len(fields), .18 if args.goal_dwell else .22)
    rng = np.random.default_rng(9209)
    seeds, replicas = search_panel()
    pool = SubprocVecEnv([partial(evaluation_env, args.bias_profile, replicas=replicas,
                                  onset_jitter=True)] * args.workers,
                          start_method="spawn")
    trials = []
    try:
        baseline = score(evaluate_parallel(model, pool, seeds, .30))
        for epoch in range(1, 5):
            candidates = rng.normal(mean, std, size=(16, len(fields))).clip(0., 1.)
            if seed_profile is not None and epoch == 1:
                candidates[0] = mean
            # Resample duplicates from bound clipping so there are distinct finalists.
            seen = {tuple(row["normalized"]) for row in trials}
            rows = []
            for index, x in enumerate(candidates):
                while tuple(x) in seen:
                    x = rng.normal(mean, std).clip(0., 1.)
                seen.add(tuple(x))
                if seed_profile is not None and epoch == 1 and index == 0:
                    selected = seed_profile
                else:
                    selected = profile(zip(fields, (lo + x * (hi - lo)).tolist()), goal_dwell=args.goal_dwell)
                pool.env_method("set_reference", selected)
                result = evaluate_parallel(model, pool, seeds, .30)
                rows.append({"round": epoch, "profile": selected, "normalized": x.tolist(), "score": score(result),
                             "full": result["successes"], "max_clean_seated_hold_s": result["max_clear_seated_hold_s"]})
            rows.sort(key=lambda row: row["score"], reverse=True)
            trials.extend(rows)
            elite = np.array([row["normalized"] for row in rows[:4]])
            mean = elite.mean(axis=0)
            std = np.maximum(elite.std(axis=0), .055)
            print(f"round {epoch}: best {rows[0]['score']}, baseline {baseline}", flush=True)
    finally:
        pool.close()
    best = sorted(trials, key=lambda row: row["score"], reverse=True)[:2]
    return {"seeds": seeds, "replicas": replicas, "baseline_score": baseline, "trials": trials, "finalists": best,
            "initial_profile": seed_profile, "bounds": bounds}


def validate(model, args, search):
    from stable_baselines3.common.vec_env import SubprocVecEnv

    from lift_v7_train import evaluate_parallel
    from smoke import save

    held = held_out_seeds()
    goals = DWELL_GOALS if args.goal_dwell else GOALS
    factory = partial(evaluation_env, args.bias_profile, replicas=held)
    pool = SubprocVecEnv([factory] * args.workers, start_method="spawn")
    rows = []
    try:
        for index, selected in enumerate([None] + [row["profile"] for row in search["finalists"]]):
            pool.env_method("set_reference", selected)
            results = [evaluate_parallel(model, pool, VALIDATION_SEEDS, goal) for goal in goals]
            stress = evaluate_parallel(model, pool, list(held), .15)
            qualified = passes(results, goal_dwell=args.goal_dwell)
            rows.append({"profile": selected, "validation": results, "hard_015": stress, "passed": qualified,
                         "passed_with_94_floor": passes(results, goal_dwell=args.goal_dwell, minimum_short=94)})
            summary = [(r["hold_goal_s"], r["successes"], r["falls"]) for r in results]
            print(f"candidate {index}: {summary}; hard .15 {stress['successes']}/{stress['falls']} full/falls", flush=True)
    finally:
        pool.close()
    winners = [row for row in rows[1:] if row["passed"]]
    gate_index = goals.index(.23)
    best = max(winners, key=lambda row: (row["validation"][gate_index]["wilson_lcb"], -row["validation"][gate_index]["falls"],
                                         row["validation"][-1]["successes"], -row["hard_015"]["falls"]), default=None)
    if best is not None:
        save(args.winner, best["profile"])
    return {"goals": goals, "results": rows, "winner": best["profile"] if best else None,
            "short_full_floor": 90 if args.goal_dwell else 94}


def probe(model, args, seed_profile):
    original = profile({key: value for key, value in seed_profile["parameters"].items() if key != "dwell_margin_s"})
    env = evaluation_env(args.bias_profile)
    cases = []
    try:
        for name, selected in (("nominal", None), ("v9 finalist 2", original), ("v9b dwell", seed_profile)):
            env.set_reference(selected)
            for seed in PROBE_SEEDS:
                env.assign_cases([seed], .30)
                obs, _ = env.reset()
                task = env.task
                phase = None
                transitions = []
                raised = longest = 0
                while True:
                    t = window_time(task, task.k - task.peak_tick)
                    obs, _, done, truncated, info = env.step(model.predict(obs, deterministic=True)[0])
                    if task.phase != phase:
                        phase = task.phase
                        transitions.append({"phase": phase, "window_s": t, "cap_N": float(task.caps[1]),
                                            "pull_N": task.pull_force})
                    raised = raised + 1 if info["lift_window"] and task.caps[1] < 5. and info["clearance_mm"] > 0. else 0
                    longest = max(longest, raised)
                    if done or truncated:
                        break
                case = {"profile": name, "seed": seed, "longest_clear_cap_s": longest * task.period,
                        "clean_seated_hold_s": info["clear_seated_hold_s"], "full": info["target_replanted"],
                        "fell": info["fell"], "reference_release_start_s": task.dwell_release_at_s,
                        "transitions": transitions}
                cases.append(case)
                print(f"{name} seed {seed}: clear {case['longest_clear_cap_s']:.3f}s, "
                      f"seated {case['clean_seated_hold_s']:.3f}s, full {case['full']}", flush=True)
        timing = {"window_s": task.window, "place_deadline_s": task.place_deadline, "recovery_s": task.recovery}
    finally:
        env.close()
    return {"hold_goal_s": .30, "timing": timing, "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("probe", "search", "validate"))
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--bias-profile", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--search-report", type=Path)
    parser.add_argument("--winner", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--goal-dwell", action="store_true", help="search or validate the v9b hold-conditioned reference")
    parser.add_argument("--seed-report", type=Path, help="v9 validation report containing finalist 2")
    args = parser.parse_args()
    if (not 1 <= args.workers <= len(VALIDATION_SEEDS) or args.out.exists()
            or (args.stage == "validate" and (not args.search_report or not args.winner or args.winner.exists()))
            or (args.winner and args.winner.resolve() == args.out.resolve())):
        parser.error("provide unused outputs and, for validation, a search report and winner path")
    provenance = dict(policy_sha256=policy_digest(args.policy), bias_sha256=policy_digest(args.bias_profile),
                      shoe_gap_ticks=1)
    base_provenance = provenance.copy()
    if args.goal_dwell:
        provenance["goal_dwell"] = True
    metadata = checkpoint_metadata(args.policy)
    if not metadata or metadata["coordinates"] != COORDINATES or metadata["bias_sha256"] != provenance["bias_sha256"]:
        parser.error("expected the frozen v8i oracle checkpoint and matching bias")
    seed_profile = None
    if args.stage == "probe" and not args.goal_dwell:
        parser.error("the probe requires --goal-dwell")
    if args.goal_dwell and args.stage in ("probe", "search"):
        if not args.seed_report:
            parser.error("--goal-dwell requires --seed-report for probe and search")
        seeded = json.loads(args.seed_report.read_text(encoding="utf-8"))
        if seeded["provenance"] != base_provenance or len(seeded["results"]) != 3:
            parser.error("use the matching v9 validation report with two finalists")
        finalist = read_profile(seeded["results"][2]["profile"])
        if finalist is None or finalist["schema"] != 1:
            parser.error("expected the original v9 finalist 2")
        seed_profile = profile({**finalist["parameters"], "dwell_margin_s": .05}, goal_dwell=True)
    search = None
    if args.stage == "validate":
        search = json.loads(args.search_report.read_text(encoding="utf-8"))
        if search["provenance"] != provenance or len(search["finalists"]) != 2:
            parser.error("search report must contain two finalists for this actor and bias")

    import torch
    from stable_baselines3 import PPO

    from smoke import save

    torch.set_num_threads(1)
    model = PPO.load(args.policy, device="cpu")
    model.policy.set_training_mode(False)
    if args.stage == "probe":
        result = probe(model, args, seed_profile)
    elif search is None:
        result = run_search(model, args, seed_profile)
    else:
        result = validate(model, args, search)
    save(args.out, {"provenance": provenance, **result})


if __name__ == "__main__":
    main()
