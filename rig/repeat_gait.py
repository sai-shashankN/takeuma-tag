"""Train and verify a two-swing policy reused for consecutive walking cycles."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from balance_lab import Trial
from contact_swing import CONTACT_CENTER, CONTACT_SPAN, PATH_CENTER, PATH_SPAN, create_motion
from landing_planner import pose, restore, snapshot
from recovery import Start, write_checkpoint
from rolling_gait import Policy, load_policies, save_policy
from sequence_lab import lineage, options, play, swing_score
from third_step import FREE_CENTER, FREE_SPAN
from walk_curriculum import load_tuning
from walk_handoff import capture_point


FORMAT = "takeuma-repeating-gait-v1"
WORKER = None


def action_json(action):
    return {"name": action.name, "values": action.values.tolist(), "contact": action.contact.tolist(),
            "tip_path": action.path.tolist() if action.path is not None else None,
            "seconds": action.seconds, "side": action.side}


def action_from_json(row):
    return Policy(row["name"], np.asarray(row["values"]), np.asarray(row["contact"]),
                  np.asarray(row["tip_path"]) if row["tip_path"] is not None else None,
                  row["seconds"], row["side"])


def clip_shift(value, center, span, delta):
    return np.clip(value + span * np.tanh(delta), center - span, center + span)


def mutate(action, vector):
    start = len(FREE_CENTER)
    middle = start + len(CONTACT_CENTER)
    values = clip_shift(action.values, FREE_CENTER, FREE_SPAN, vector[:start])
    contact = clip_shift(action.contact, CONTACT_CENTER, CONTACT_SPAN, vector[start:middle])
    if action.path is None and not np.any(vector[middle:-1]):
        path = None
    else:
        base_path = action.path if action.path is not None else np.r_[0., PATH_CENTER[1:6], 0., 0., 0.]
        path = clip_shift(base_path, PATH_CENTER, PATH_SPAN, vector[middle:-1])
    horizon = float(np.clip(action.seconds + .40 * np.tanh(vector[-1]), 1.40, 2.65))
    return replace(action, values=values, contact=contact, path=path, seconds=horizon)


def make_motions(chain, tuning, actions):
    return [create_motion(chain, tuning, a.side, a.contact, a.path) for a in actions]


def adjust_to_landing(chain, action, gain):
    if action.path is None or not np.any(gain):
        return action
    data, robot = chain.data, chain.robot
    tips = data.geom_xpos[robot.tip_ids, :2]
    relative = tips[action.side] - tips[1 - action.side]
    width = abs(relative[1])
    _, velocity = capture_point(chain)
    stride_target = np.clip(.10 - relative[0], .115, .27)
    path = action.path.copy()
    path[1] = np.clip(path[1] + gain[0] * (stride_target - path[1]), .082, .28)
    path[2] = np.clip(path[2] + .36 * gain[1] * np.tanh((width - .33) / .16), 0., .70)
    values = action.values.copy()
    values[7] = np.clip(values[7] + .16 * gain[2] * np.tanh(velocity[0] / .19), .06, .78)
    return replace(action, path=path, values=values)


def play_cycle(chain, tuning, actions, count, observer=None, motions=None, gains=None):
    """Apply the same two actions in the same order without resetting between swings."""
    start_pose = pose(chain)
    rows, deviations, applied = [], [], []
    if motions is None:
        motions = make_motions(chain, tuning, actions)
    for index in range(count):
        action = actions[index % 2]
        if gains is not None:
            action = adjust_to_landing(chain, action, gains[index % 2])
        applied.append(action)
        motion = motions[index % 2]
        motion.contact, motion.tip_path = action.contact, action.path
        row = motion.walk(action.values, action.seconds, observer)
        rows.append(row)
        if not row["strict"]:
            break
        if index % 2 == 1:
            difference = pose(chain) - start_pose
            deviations.append(round(float(np.linalg.norm(difference)), 6))
    return rows, deviations, applied


def prepare(args):
    route = lineage(args.start)
    tuning = load_tuning(args.tuning)
    result, chain = play(args, tuning, route, Trial(Start("nominal")))
    if not result["passed"]:
        raise ValueError("The initial walking sequence did not pass")
    return route, tuning, chain


def worker(args, actions):
    global WORKER
    _, tuning, chain = prepare(args)
    WORKER = (tuning, chain, snapshot(chain), actions, make_motions(chain, tuning, actions),
              args.steps, args.cycle_weight, args.adaptive)


def evaluate(vector):
    tuning, chain, begin, source, motions, count, cycle_weight, adaptive = WORKER
    restore(chain, begin)
    fixed = vector[:, :-3] if adaptive else vector
    gains = np.tanh(vector[:, -3:]) if adaptive else None
    actions = [mutate(a, delta) for a, delta in zip(source, fixed)]
    rows, deviations, _ = play_cycle(chain, tuning, actions, count, motions=motions, gains=gains)
    strict = sum(row["strict"] for row in rows)
    value = sum(swing_score(row, balanced=True, travel_weight=22, drift_weight=215)
                for row in rows)
    value -= cycle_weight * sum(deviations)
    return strict, float(value), rows, deviations


def fit(args):
    start = lineage(args.start)
    bank = load_policies(args.initial)
    next_side = (len(start) + 3) % 2
    latest = {action.side: action for action in bank}
    if len(latest) != 2:
        raise ValueError("Training needs a seed swing in both directions")
    sources = [latest[next_side], latest[1 - next_side]]
    if any(action.contact is None or action.path is not None and action.path.shape != PATH_CENTER.shape
           for action in sources):
        raise ValueError("Training seeds must use contact feedback and the standard tip-path settings")
    rng = np.random.default_rng(args.seed)
    size = len(FREE_CENTER) + len(CONTACT_CENTER) + len(PATH_CENTER) + 1
    center = np.zeros((2, size + (3 if args.adaptive else 0)))
    spread, incumbent = np.full_like(center, args.spread), center.copy()
    best = (-1, -np.inf)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=worker, initargs=(args, sources)) as pool:
        for generation in range(1, args.generations + 1):
            samples = rng.normal(center, spread, (args.population - 2, *center.shape))
            samples[::3, 0] = incumbent[0]
            samples[1::3, 1] = incumbent[1]
            candidates = [incumbent, center, *np.clip(samples, -3.5, 3.5)]
            ratings = list(pool.map(evaluate, candidates))
            order = sorted(range(len(ratings)), key=lambda i: ratings[i][:2], reverse=True)
            winner = ratings[order[0]]
            if winner[:2] > best:
                incumbent, best = candidates[order[0]].copy(), winner[:2]
                fixed = incumbent[:, :-3] if args.adaptive else incumbent
                actions = [mutate(a, delta) for a, delta in zip(sources, fixed)]
                latest = {
                    "format": FORMAT, "seed": args.seed, "generation": generation,
                    "start": args.start.name, "actions": [action_json(a) for a in actions],
                    "requested_steps": args.steps, "training_steps": winner[0],
                    "training_metrics": winner[2], "cycle_pose_deviations": winner[3],
                    **({"adaptive_gains": np.tanh(incumbent[:, -3:]).tolist()} if args.adaptive else {}),
                }
                write_checkpoint(args.output, latest)
            if args.archive_every and (generation in (1, args.generations) or generation % args.archive_every == 0):
                path = args.output.with_name(f"{args.output.stem}-seed-{args.seed}-g{generation:04d}{args.output.suffix}")
                saved = {**latest, "archived_at_generation": generation}
                if path.exists():
                    if json.loads(path.read_text(encoding="utf-8")) != saved:
                        raise FileExistsError(path)
                else:
                    write_checkpoint(path, saved)
            elite = np.stack([candidates[i] for i in order[:max(4, args.population // 5)]])
            center = .24 * center + .76 * elite.mean(axis=0)
            spread = np.maximum(.038, .76 * spread + .24 * elite.std(axis=0))
            if generation == 1 or generation % 10 == 0 or generation == args.generations:
                print(f"Cycle {generation}/{args.generations}: {best[0]}/{args.steps} strict steps, "
                      f"score {best[1]:.3f}", flush=True)


def verify(args):
    record = json.loads(args.initial[0].read_text(encoding="utf-8"))
    if record["format"] != FORMAT:
        raise ValueError("Invalid repeat controller")
    route, tuning, chain = prepare(args)
    actions = [action_from_json(row) for row in record["actions"]]
    if len(actions) != 2 or [a.side for a in actions] != [(len(route) + 3) % 2, (len(route) + 4) % 2]:
        raise ValueError("The controller starts with the other support side")
    gains = record.get("adaptive_gains")
    if gains is not None:
        gains = np.asarray(gains, dtype=float)
        if gains.shape != (2, 3) or not np.isfinite(gains).all():
            raise ValueError("Invalid landing adaptation gains")
    rows, deviations, applied = play_cycle(chain, tuning, actions, args.steps, gains=gains)
    if args.save:
        for i, row in enumerate(rows):
            if not row["strict"]:
                break
            path = save_policy(args.start.parent, args.output.stem, route, len(route) + 3, applied[i], row)
            route.append((path, {}))
    count = sum(row["strict"] for row in rows)
    write_checkpoint(args.output, {
        "start": args.start.name, "controller": args.initial[0].name, "requested_steps": args.steps,
        "completed_steps": count, "end_s": round(float(chain.data.time), 3), "steps": rows,
        "cycle_pose_deviations": deviations,
    })
    print(f"Repeated pair completed {count}/{args.steps} additional steps", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "verify"))
    options(parser, fixtures=False)
    parser.add_argument("--start", type=Path, required=True)
    parser.add_argument("--initial", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--generations", type=int, default=80)
    parser.add_argument("--population", type=int, default=26)
    parser.add_argument("--spread", type=float, default=.63)
    parser.add_argument("--cycle-weight", type=float, default=1.9)
    parser.add_argument("--archive-every", type=int, default=0)
    parser.add_argument("--adaptive", action="store_true", help="learn how reach and timing respond to the current landing")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    if (min(args.steps, args.workers, args.generations) < 1 or args.population < 6
            or args.archive_every < 0 or args.cycle_weight < 0 or args.spread <= 0
            or not np.isfinite([args.cycle_weight, args.spread]).all()):
        parser.error("invalid repeated gait settings")
    if args.mode == "train":
        fit(args)
    else:
        verify(args)


if __name__ == "__main__":
    main()
