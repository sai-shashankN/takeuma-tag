"""Search independently for a per-step schedule on each nominal v4.2 start."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

import gpu_multistep_sched as gpu
import step_multistep_sched as cpu
from step_search_multistep import SPACE, score

SEEDS = np.arange(8)
POPULATION = 1024
ELITES = round(POPULATION * .10)
LO, HI = np.array([SPACE[key] for key in cpu.SCHEDULE_KEYS]).T
OUT = Path(__file__).resolve().parent / "oracle-sched"
TICK = gpu.gm.TICK


def metrics(row):
    peak = row["peak_vx"]
    return {key: row[key] for key in ("n_steps", "end_s", "fell", "back_tilt_deg", "walk_vx_range", "score")} | {
        "peak_vx": peak if peak is not None and np.isfinite(peak) else None,
    }


def check(params):
    rng = np.random.default_rng(0)
    schedules = rng.uniform(LO, HI, size=(2, cpu.K, len(cpu.SCHEDULE_KEYS)))
    seeds = np.tile(SEEDS[:4], len(schedules))
    batches = np.repeat(schedules, 4, axis=0)
    fixed = np.repeat(gpu.gm.params_matrix([params]), len(seeds), axis=0)
    rollout = gpu.ScheduledRollout(len(seeds), dr=None)
    results = rollout.run(fixed, batches, seeds)
    ref, frozen = cpu.ms.fp.load_inputs()
    passed = 0
    for world, (seed, schedule) in enumerate(zip(seeds, batches)):
        cpu_row, _ = cpu.run(ref, frozen, int(seed), params, schedule)
        gpu_row = gpu.gm.gpu_row(results, world, seed=int(seed))
        catches_equal = cpu_row["n_steps"] == gpu_row["n_steps"]
        cpu_ticks = [(round(t / TICK), side) for t, side, *_ in cpu_row["steps"]]
        gpu_ticks = [(round(t / TICK), side) for t, side, *_ in gpu_row["steps"]]
        end_tick_diff = round(gpu_row["end_s"] / TICK) - round(cpu_row["end_s"] / TICK)
        ticks_equal = cpu_ticks == gpu_ticks and end_tick_diff == 0
        passed += catches_equal and ticks_equal
        print(json.dumps(dict(schedule=world // 4, seed=int(seed), catches_equal=catches_equal,
                              ticks_equal=ticks_equal, cpu_catches=cpu_ticks, gpu_catches=gpu_ticks,
                              end_tick_diff=end_tick_diff)), flush=True)
    print(f"{passed}/{len(seeds)} starts match catch counts, catch ticks and end ticks exactly.")
    return 0 if passed == len(seeds) else 1


def replay_bests(out, params, winners):
    ref, frozen = cpu.ms.fp.load_inputs()
    cpu.ms.event.OUT = out
    ranked = sorted(winners, key=lambda winner: winner["gpu"]["score"], reverse=True)
    labels = {ranked[0]["seed"]: "best", ranked[len(ranked) // 2]["seed"]: "median"}
    for winner in winners:
        seed = winner["seed"]
        row, trace = cpu.run(ref, frozen, seed, params, winner["schedule"], record=True)
        vx = [sample["com_vx"] for sample in trace[1:] if sample["t"] > 1.]
        row["over_speed"] = float(np.mean(np.maximum(0., np.asarray(vx) - .60))) if vx else 0.
        row["score"] = float(score(row))
        # The trace stores the command's velocity alongside the following pose and timestamp.
        if row["steps"]:
            first_tick = round(row["steps"][0][0] / TICK)
            walk = [sample["com_vx"] for sample in trace[first_tick + 1:]]
            row["walk_vx_range"] = [min(walk), max(walk)] if walk else None
        replay = metrics(row)
        pace = replay["walk_vx_range"]
        replay["walking_goal"] = bool(
            row["n_steps"] >= 8 and not row["fell"]
            and round(row["end_s"] / TICK) >= round(params["horizon_s"] / TICK)
            and pace and pace[0] >= .20 and pace[1] <= .60
        )
        winner["cpu"] = replay
        cpu.ms.event.write_json(out / f"seed-{seed}-best.json", winner)
        print(json.dumps(dict(cpu_replay=seed, **replay)), flush=True)
        if seed in labels:
            fate = "falls" if row["fell"] else "stops"
            speed = f", with a peak forward speed of {row['peak_vx']:.2f} m/s" if row["peak_vx"] is not None else ""
            caption = f"Start {seed} makes {row['n_steps']} catches and {fate} at {row['end_s']:.3f} seconds{speed}."
            cpu.ms.event.publish(ref, labels[seed], trace, caption)


def search(params, rounds, out):
    rng = np.random.default_rng(0)
    mean = np.repeat(cpu.constant_schedule(params)[None], len(SEEDS), axis=0)
    sigma = np.broadcast_to(.10 * (HI - LO), mean.shape).copy()
    seeds = np.repeat(SEEDS, POPULATION)
    fixed = np.repeat(gpu.gm.params_matrix([params]), len(seeds), axis=0)
    rollout = gpu.ScheduledRollout(len(seeds), dr=None)
    out.mkdir(parents=True, exist_ok=True)
    winners = [None] * len(SEEDS)
    with (out / "search.log").open("w", encoding="utf-8") as log:
        for rnd in range(1, rounds + 1):
            noise = rng.standard_normal((len(SEEDS), POPULATION, cpu.K, len(cpu.SCHEDULE_KEYS)))
            population = np.clip(mean[:, None] + sigma[:, None] * noise, LO, HI)
            population[:, 0] = mean
            results = rollout.run(fixed, population.reshape(len(seeds), cpu.K, -1), seeds)
            round_best = []
            for i, seed in enumerate(SEEDS.tolist()):
                offset = i * POPULATION
                rows = [gpu.gm.gpu_row(results, offset + j, seed=seed) for j in range(POPULATION)]
                scores = np.array([row["score"] for row in rows])
                order = np.argsort(-np.where(np.isfinite(scores), scores, -np.inf), kind="stable")
                elite = population[i, order[:ELITES]]
                mean[i] = elite.mean(axis=0)
                sigma[i] = np.maximum(.7 * sigma[i] + .3 * elite.std(axis=0), .02 * (HI - LO))
                top = int(order[0])
                summary = metrics(rows[top])
                winner = winners[i]
                if not np.isfinite(summary["score"]):
                    raise RuntimeError(f"no finite score for start {seed} in round {rnd}")
                if winner is None or summary["score"] > winner["gpu"]["score"]:
                    winner = dict(seed=seed, round=rnd, model="v4.2", params=params,
                                  schedule_keys=cpu.SCHEDULE_KEYS, schedule=population[i, top].tolist(), gpu=summary)
                    winners[i] = winner
                    cpu.ms.event.write_json(out / f"seed-{seed}-best.json", winner)
                round_best.append(dict(seed=seed, **summary))
            line = json.dumps(dict(round=rnd, per_seed=round_best))
            print(line, flush=True)
            print(line, file=log, flush=True)
    replay_bests(out, params, winners)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare two random schedules on four starts")
    parser.add_argument("--rounds", type=int, default=25)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    if not gpu.gm.torch.cuda.is_available() or not gpu.gm.wp.is_cuda_available():
        parser.exit(1, "A CUDA device is required for the scheduled rollouts.\n")
    if os.environ.get("TAKEUMA_STRAP_MODEL", "v4.2") != "v4.2":
        parser.error("the oracle requires the v4.2 model")
    params = cpu.base_params()
    if args.check:
        return check(params)
    search(params, args.rounds, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
