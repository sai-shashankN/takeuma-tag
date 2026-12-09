"""Train the ninth swing from a bank of distinct, verified eighth landings."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import count
import math
from pathlib import Path
import shutil

import numpy as np

from continuous_train import MIN_FREE_BYTES, exclusive, read, stage_checkpoint, write
from joint_gait import PATH_BOUNDS, START, WIDTH, archive, mutate, seed_policy
from landing_planner import restore, snapshot
from repeat_gait import action_from_json, action_json, make_motions, prepare
from rolling_gait import save_policy
from sequence_lab import lineage, options, swing_score, verify


RIG = Path(__file__).resolve().parent
WALKING = RIG / "walking"
SCALE = np.array([.030, .025, .090, .070])
WORKER = None


class TorsoBalance:
    def __init__(self):
        self.next_sample = 0.
        self.angles = []

    def observe(self, chain, _phase):
        if chain.data.time >= self.next_sample:
            self.next_sample = float(chain.data.time) + .025
            up = float(chain.data.xmat[chain.robot.rider, 8])
            self.angles.append(math.degrees(math.acos(max(-1., min(1., up)))))

    def record(self, row):
        row["torso_lean_peak_deg"] = round(max(self.angles), 2)
        row["torso_lean_rms_deg"] = round(math.sqrt(sum(a * a for a in self.angles) / len(self.angles)), 2)


def swing(motion, action):
    motion.contact, motion.tip_path = action.contact, action.path
    balance = TorsoBalance()
    row = motion.walk(action.values, action.seconds, observer=balance.observe)
    balance.record(row)
    return row


def prepare_worker(args, eighth, ninth):
    global WORKER
    _, tuning, chain = prepare(args)
    WORKER = chain, snapshot(chain), make_motions(chain, tuning, [eighth, ninth]), {}


def land(action):
    chain, begin, motions, _ = WORKER
    restore(chain, begin)
    row = swing(motions[0], action)
    tips = chain.data.geom_xpos[chain.robot.tip_ids, :2]
    descriptor = [*(tips[action.side] - tips[1 - action.side]).tolist(), *row["com_velocity_m_s"]]
    return row, descriptor


def follow(job):
    branch, eighth, ninth = job
    chain, _, motions, cache = WORKER
    if branch not in cache:
        row, _ = land(eighth)
        if not row["strict"]:
            raise RuntimeError("An archived eighth landing failed to replay")
        cache[branch] = snapshot(chain), row["torso_lean_rms_deg"]
    landing_state, eighth_lean = cache[branch]
    restore(chain, landing_state)
    row = swing(motions[1], ninth)
    error = max(0., .100 - row["advance_m"]) / .100
    error += max(0., .25 - row["final_mounted_s"]) / .25
    error += max(0., row["drift_m"] - .020) / .020
    error += max(0., .10 - row["single_support_s"]) / .10
    error += max(0., .015 - row["lift_m"]) / .015
    score = swing_score(row, balanced=True, travel_weight=14, drift_weight=80) - 32 * error - 8 * row["fell"]
    score -= .18 * row["torso_lean_rms_deg"] + .04 * row["torso_lean_peak_deg"] + .12 * eighth_lean
    return (int(row["strict"]), float(score)), row


def add_landing(lanes, folder, route, action, row, descriptor):
    # A generation may be replayed after interruption before the state is committed.
    tag = f"landing-{len(lanes) + 1:02d}"
    path = folder / f"{tag}-step-8.json"
    if not path.exists():
        save_policy(folder, tag, route, 8, action, row)
    lane = {"id": tag, "checkpoint": path.name, "eighth": action_json(action), "landing": row,
            "descriptor": descriptor, "visits": 0, "best": [-1, -1e9], "ninth": None}
    lanes.append(lane)
    return lane


def proposals(rng, original, lanes, count_proposals):
    sources = [original, *(action_from_json(lane["eighth"]) for lane in lanes)]
    noise = rng.normal(0., .17, (count_proposals, WIDTH))
    noise *= rng.random(noise.shape) < .14
    noise[::2, -1] += rng.normal(0., .11, len(noise[::2]))
    return [mutate(sources[index % len(sources)], delta) for index, delta in enumerate(noise)]


def choose_landing(lanes, candidates, ratings):
    origin = np.array([lane["descriptor"] for lane in lanes])
    distant = []
    for action, (row, descriptor) in zip(candidates, ratings):
        if (row["strict"] and row["capture_distance_m"] <= .10
                and np.linalg.norm(descriptor[2:]) <= .25
                and row["torso_lean_rms_deg"] <= lanes[0]["landing"]["torso_lean_rms_deg"] + 1.):
            distance = float(np.linalg.norm((descriptor - origin) / SCALE, axis=1).min())
            if distance >= 1.:
                distant.append((distance - .040 * row["torso_lean_rms_deg"], action, row, descriptor))
    if distant:
        _, action, row, descriptor = max(distant, key=lambda item: item[0])
        return action, row, descriptor
    return None


def fit(args, folder, log):
    args.start = folder / START
    state_path = folder / "state.json"
    rng = np.random.default_rng(args.seed)
    if state_path.exists():
        state = read(state_path)
        if state.get("verified"):
            return
        rng.bit_generator.state = state["rng"]
    else:
        stage_checkpoint(folder, START)
        historical = WALKING / "joint-training"
        checkpoint = (historical / read(historical / "state.json")["snapshot"]) if args.seed_pair is None else args.seed_pair
        baseline = seed_policy(checkpoint.with_name(checkpoint.name.replace("-step-9.json", "-step-8.json")))
        ninth = [seed_policy(path) for path in [checkpoint, *args.ninth_library]]
        past = [seed_policy(path) for path in args.eighth_library]
        if baseline.side != 0 or any(action.side != 0 for action in past) or any(action.side != 1 for action in ninth):
            raise ValueError("Seed files must end on their respective eighth or ninth step")
        if any(a.contact is None or a.path is None or len(a.path) not in PATH_BOUNDS for a in [baseline, *ninth, *past]):
            raise ValueError("Seed files must contain supported contact and tip-path settings")
        state = {"generation": 0, "lanes": [], "eighth_source": action_json(baseline),
                 "ninth_sources": [action_json(a) for a in ninth], "eighth_library": [action_json(a) for a in past]}
    baseline = action_from_json(state["eighth_source"])
    ninth = [action_from_json(action) for action in state["ninth_sources"]]
    past = [action_from_json(action) for action in state["eighth_library"]]
    lanes = state["lanes"]
    route = lineage(args.start)
    stop = folder / "stop.request"
    stop.unlink(missing_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=prepare_worker, initargs=(args, baseline, ninth[0])) as pool:
        if not lanes:
            row, descriptor = pool.submit(land, baseline).result()
            if not row["strict"]:
                raise RuntimeError("The previous eighth landing did not pass")
            add_landing(lanes, folder, route, baseline, row, descriptor)
        for _ in range(args.generations) if args.generations else count():
            if stop.exists() or shutil.disk_usage(folder).free < MIN_FREE_BYTES:
                print("Training stopped at the last saved generation.", file=log, flush=True)
                return
            generation = state["generation"] + 1
            if len(lanes) < args.landings:
                candidates = proposals(rng, baseline, lanes, args.explore)
                if generation == 1:
                    candidates = past + candidates
                result = choose_landing(lanes, candidates, pool.map(land, candidates))
                if result:
                    lane = add_landing(lanes, folder, route, *result)
                    print(f"Archived {lane['id']} at generation {generation}: {lane['descriptor']}", file=log, flush=True)
            lane = min(lanes, key=lambda row: row["visits"])
            eighth_action = action_from_json(lane["eighth"])
            current = action_from_json(lane["ninth"]) if lane["ninth"] else ninth[0]
            delta = rng.normal(0., .16 if lane["visits"] % 12 else .24, (args.population, WIDTH))
            delta *= rng.random(delta.shape) < .18
            candidates = [current, *ninth, *(mutate(current, raw) for raw in delta)]
            ranked = pool.map(follow, ((lane["id"], eighth_action, action) for action in candidates))
            (rank, row), action = max(zip(ranked, candidates), key=lambda item: item[0][0])
            lane["visits"] += 1
            if rank > tuple(lane["best"]):
                lane.update(best=list(rank), ninth=action_json(action), metrics=row)
                tag = f"{lane['id']}-g{generation:06d}"
                if not (folder / f"{tag}-step-9.json").exists():
                    save_policy(folder, tag, [*route, (folder / lane["checkpoint"], {})], 9, action, row)
            best = max(lanes, key=lambda entry: entry["best"])
            state.update(generation=generation, rng=rng.bit_generator.state,
                         best=[best["best"][0] + 1, best["best"][1]], metrics=[best["landing"], best["metrics"]])
            if generation == 1 or generation % args.archive_every == 0 or best["best"][0]:
                sources = [action_from_json(best[key]) for key in ("eighth", "ninth")]
                path = archive(folder, args.start, generation, sources, np.zeros((2, WIDTH)), state["metrics"])
                state["snapshot"] = path.name
                if best["best"][0]:
                    report = verify(args, path)
                    write(path.with_name(f"{path.stem}-live.json"), report)
                    if report["cases"][0]["passed"] and len(report["passes_by_step"]) == 9:
                        state["verified"] = path.name
            write(state_path, state)
            lead = best["metrics"]
            print(f"Generation {generation}: {state['best'][0]}/2 strict, score {state['best'][1]:.3f}, "
                  f"swing 9 advanced {lead['advance_m'] * 1000:.0f} mm, "
                  f"both pegs loaded {lead['final_mounted_s']:.2f} s", file=log, flush=True)
            if state.get("verified"):
                print(f"Verified nine nominal steps: {state['verified']}", file=log, flush=True)
                return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options(parser, fixtures=False)
    parser.add_argument("--directory", type=Path, default=WALKING / "landing-bank-balanced")
    parser.add_argument("--seed-pair", type=Path)
    parser.add_argument("--eighth-library", type=Path, nargs="*", default=[
        WALKING / "recovery" / name for name in ("eighth-continuous.json", "eighth-shove-trained.json")])
    parser.add_argument("--ninth-library", type=Path, nargs="*", default=[
        WALKING / "recovery" / "ninth-after-pair-seed-912913-g0058.json"])
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--population", type=int, default=15)
    parser.add_argument("--explore", type=int, default=24)
    parser.add_argument("--landings", type=int, default=6)
    parser.add_argument("--generations", type=int, default=0)
    parser.add_argument("--archive-every", type=int, default=8)
    args = parser.parse_args()
    if min(args.workers, args.population, args.explore, args.landings, args.archive_every) < 1 or args.generations < 0:
        parser.error("Invalid training size")
    if args.seed_pair and not args.seed_pair.name.endswith("-step-9.json"):
        parser.error("The seed pair must name its step-9.json checkpoint")
    args.shove, args.variations, args.strength, args.grip = 0., 0, 0., 0.
    folder = args.directory.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    with exclusive(folder / "trainer.lock"), (folder / "training.log").open("a", encoding="utf-8") as log:
        fit(args, folder, log)


if __name__ == "__main__":
    main()
