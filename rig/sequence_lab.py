"""Train and verify alternating stilt swings after a continuous lead-in."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np

from balance_lab import Trial, starts
from contact_swing import (CONTACT_CENTER, CONTACT_NAMES, CONTACT_SPAN, PATH_CENTER, PATH_SPAN,
                           RESEAT_CENTER, RESEAT_SPAN,
                           SUPPORT_CENTER, SUPPORT_SPAN,
                           contact_parameters, create_motion, tip_path_parameters)
from recovery import Start, write_checkpoint
from third_step import (FORMAT, FREE_CENTER, FREE_SETTINGS, FREE_SPAN,
                        configure_bridge, construct, read_checkpoint, swing_settings)
from walk_curriculum import load_tuning


def lineage(path):
    """Resolve the recorded prefix alongside each controller."""
    result, visited = [], set()
    while path:
        path = path.resolve()
        if path in visited:
            raise ValueError("The recorded swing prefix contains a cycle")
        visited.add(path)
        record = read_checkpoint(path)
        result.append((path, record))
        parent = record.get("after")
        path = path.with_name(parent) if parent else None
    return list(reversed(result))


def options(parser, fixtures=True):
    rig = Path(__file__).resolve().parent
    parser.add_argument("--first", type=Path, default=rig / "plant-profile.json")
    parser.add_argument("--baseline", type=Path, default=rig / "step-policy.json")
    parser.add_argument("--tuning", type=Path, default=rig / "chained-tune.json")
    parser.add_argument("--seed", type=int, default=861_231)
    if fixtures:
        parser.add_argument("--variations", type=int, default=0)
        parser.add_argument("--strength", type=float, default=.012)
        parser.add_argument("--grip", type=float, default=.045)


def create_chain(args, path, record, trial):
    second = path.with_name(record["feedback"]) if record.get("feedback") else None
    chain = construct(args.baseline, args.first, second, trial)
    configure_bridge(chain, record)
    return chain


def play_prelude(chain, path, prelude, observer=None):
    from standing_handoff import hold, read_controller

    weights, transfer, ramp = read_controller(path.with_name(prelude["controller"]))
    return hold(chain, weights, prelude["seconds"], observer=observer, transfer=transfer, ramp=ramp)


def play(args, tuning, route, trial, observer=None, pulse=None):
    path, first = route[0]
    chain = create_chain(args, path, first, trial)
    def prefix_frame(current, stage):
        observer(1 if stage == "right" else 2, current)

    prior = chain.verify(tuning, observer=prefix_frame if observer else None)
    result = {"first_two": prior, "steps": []}
    if prior["passed"]:
        for number, (path, record) in enumerate(route, 3):
            def frame(current, stage):
                observer(number, current)
            prelude = None
            if record.get("prelude"):
                prelude = play_prelude(chain, path, record["prelude"],
                                       (lambda current: observer(number, current)) if observer else None)
                if not prelude["passed"]:
                    result.setdefault("failed_handoffs", []).append({"step": number, **prelude})
                    break
            motion = create_motion(chain, tuning, number % 2, record.get("contact"), record.get("tip_path"))
            shove = pulse if number == len(route) + 2 else None
            row = motion.walk(swing_settings(record), record["horizon_s"], frame if observer else None, shove)
            if prelude is not None:
                row["prelude"] = prelude
            result["steps"].append(row)
            if not row["strict"]:
                break
    result["passed"] = prior["passed"] and len(result["steps"]) == len(route) and all(
        row["strict"] for row in result["steps"])
    return result, chain


def verify(args, path, observer=None):
    route = lineage(path)
    tuning = load_tuning(args.tuning)
    rows = []
    for trial, pulse in cases(args):
        row, _ = play(args, tuning, route, trial, observer, pulse)
        rows.append({"start": trial.case.__dict__, "grip_scale": trial.friction_scale, "final_pulse": pulse, **row})
    counts = [sum(row["first_two"]["first_step"]["at_second_launch"] for row in rows),
              sum(row["first_two"]["passed"] for row in rows)]
    counts += [sum(len(row["steps"]) > i and row["steps"][i]["strict"] for row in rows)
               for i in range(len(route))]
    return {"seed": args.seed, "total": len(rows), "passes_by_step": counts, "cases": rows}


def cases(args, seed=None):
    key = args.seed if seed is None else seed
    if args.shove == 0:
        yield from ((trial, None) for trial in starts(key, args.variations, args.strength, args.grip))
        return
    trial = Trial(Start("nominal"))
    yield trial, None
    rng = np.random.default_rng(key)
    for _ in range(args.variations):
        when = float(rng.choice([.32, .66, .98, 1.34]))
        axis = int(rng.integers(2))
        force = float(rng.uniform(.5, 1) * args.shove * rng.choice([-1, 1]))
        yield trial, (when, axis, force)


def swing_score(row, balanced=False, travel_weight=28, alignment_weight=18, drift_weight=85):
    value = (row["score"] + travel_weight * np.clip(row["advance_m"], -.15, .14)
             + 26 * min(.07, row["lift_m"]) + 8 * min(.20, row["single_support_s"])
             - drift_weight * max(0., row["drift_m"] - .020)
             - 4 * (row["lift_m"] < .015)
             - alignment_weight * min(.35, row.get("swing_shoe_alignment_m", 0.)))
    if balanced:
        vx, vy = row["com_velocity_m_s"]
        value += (8 * row["handoff_ready"] - 12 * min(.6, row["capture_distance_m"])
                  - 3 * min(.7, abs(vx)) - 2 * min(.6, abs(vy)))
    return float(value)


WORKER = None


def train_worker(args, route):
    global WORKER
    tuning = load_tuning(args.tuning)
    motions, prepared = [], {}
    for trial, pulse in cases(args, args.seed + 77_833):
        if trial not in prepared:
            row, chain = play(args, tuning, route, trial)
            motion = None
            if row["passed"] and args.pre_hold:
                prelude = {"controller": args.pre_hold.name, "seconds": args.hold_seconds}
                row["passed"] = play_prelude(chain, args.output, prelude)["passed"]
            if row["passed"]:
                motion = create_motion(chain, tuning, (len(route) + 3) % 2,
                                       CONTACT_CENTER if args.contact else None,
                                       PATH_CENTER if args.tip_path else None)
                motion.save_start()
            prepared[trial] = motion
        motions.append((prepared[trial], pulse))
    if motions[0][0] is None:
        raise ValueError("The nominal prefix does not pass live verification")
    path_bounds = path_settings(args)
    WORKER = (
        motions, args.seconds, args.finish_balanced, args.contact, args.tip_path, path_bounds,
        args.travel_weight, args.drift_weight, args.alignment_weight,
        args.target_advance, args.target_lead, args.target_width, args.target_yaw,
    )


def path_settings(args):
    if args.support_balance:
        return SUPPORT_CENTER, SUPPORT_SPAN
    if args.reseat:
        return RESEAT_CENTER, RESEAT_SPAN
    return PATH_CENTER, PATH_SPAN


def rate(raw):
    (motions, seconds, balanced, contact, tip_path, path_bounds, travel_weight, drift_weight, alignment_weight,
     target_advance, target_lead, target_width, target_yaw) = WORKER
    count = len(FREE_CENTER)
    geometry_end = count + len(CONTACT_CENTER)
    values = FREE_CENTER + FREE_SPAN * np.tanh(raw[:count])
    geometry = CONTACT_CENTER + CONTACT_SPAN * np.tanh(raw[count:geometry_end]) if contact else None
    path_center, path_span = path_bounds
    path = path_center + path_span * np.tanh(raw[geometry_end:]) if tip_path else None
    rows = []
    for motion, pulse in motions:
        if motion is None:
            rows.append(None)
        else:
            if contact:
                motion.contact = geometry
                motion.tip_path = path
            row = motion.evaluate(values, seconds, pulse)
            tips = motion.data.geom_xpos[motion.robot.tip_ids]
            row["swing_lead_m"] = round(float(tips[motion.swing, 0] - tips[motion.support, 0]), 4)
            if target_width is not None:
                row["stance_width_m"] = round(float(abs(tips[1, 1] - tips[0, 1])), 4)
            if target_yaw is not None:
                frame = motion.data.xmat[motion.robot.rider]
                row["heading_rad"] = round(float(np.arctan2(frame[3], frame[0])), 4)
            rows.append(row)
    scores = []
    for row in rows:
        if row:
            value = swing_score(row, balanced, travel_weight, alignment_weight, drift_weight)
            if target_advance is not None:
                value -= 55 * abs(row["advance_m"] - target_advance)
            if target_lead is not None:
                value -= 42 * abs(row["swing_lead_m"] - target_lead)
            if target_width is not None:
                value -= 90 * abs(row["stance_width_m"] - target_width)
            if target_yaw is not None:
                yaw_error = row["heading_rad"] - target_yaw
                value -= 13 * abs(np.arctan2(np.sin(yaw_error), np.cos(yaw_error)))
            scores.append(value)
    return (sum(row is not None and row["strict"] for row in rows),
            sum(row is not None and row["relaxed"] for row in rows),
            float(.75 * np.mean(scores) + .25 * min(scores)), rows[0])


def fit(args):
    route = lineage(args.after)
    _, record = route[0]
    rng = np.random.default_rng(args.seed)
    center = np.zeros(len(FREE_CENTER))
    if args.initial:
        initial_record = read_checkpoint(args.initial)
        values = initial_record["settings"]
        initial = np.array([values.get(key, value) for key, value in zip(FREE_SETTINGS, FREE_CENTER)])
        center = np.arctanh(np.clip((initial - FREE_CENTER) / FREE_SPAN, -.991, .991))
    if args.contact:
        prior = initial_record.get("contact") if args.initial else None
        offset = np.arctanh(np.clip((contact_parameters(prior) - CONTACT_CENTER) / CONTACT_SPAN, -.991, .991)) if prior else (
            np.zeros(len(CONTACT_NAMES)))
        center = np.r_[center, offset]
    if args.tip_path:
        path_center, path_span = path_settings(args)
        prior_path = initial_record.get("tip_path") if args.initial else None
        initial_path = path_center.copy()
        if prior_path is not None:
            old_path = tip_path_parameters(prior_path)
            overlap = min(len(old_path), len(path_center))
            initial_path[:overlap] = old_path[:overlap]
        offset = np.arctanh(np.clip((initial_path - path_center) / path_span, -.991, .991))
        center = np.r_[center, offset]
    spread, incumbent = np.full_like(center, args.spread), center.copy()
    best = (-1, -1, -np.inf)
    latest = None
    with ProcessPoolExecutor(max_workers=args.workers, initializer=train_worker, initargs=(args, route)) as pool:
        for generation in range(1, args.generations + 1):
            draws = np.clip(rng.normal(center, spread, (args.population - 2, len(center))), -4, 4)
            candidates = [incumbent, center, *draws]
            results = list(pool.map(rate, candidates))
            order = sorted(range(len(results)), key=lambda index: results[index][:3], reverse=True)
            winner = results[order[0]]
            if winner[:3] > best:
                incumbent, best = candidates[order[0]].copy(), winner[:3]
                count = len(FREE_CENTER)
                geometry_end = count + len(CONTACT_CENTER)
                values = FREE_CENTER + FREE_SPAN * np.tanh(incumbent[:count])
                latest = {
                    "format": FORMAT, "generation": generation, "seed": args.seed, "horizon_s": args.seconds,
                    "settings": dict(zip(FREE_SETTINGS, values.tolist())), "training_strict": best[0],
                    "training_relaxed": best[1], "training_total": args.variations + 1, "nominal": winner[3],
                    "first": args.first.name, "tuning": args.tuning.name, "feedback": record.get("feedback"),
                    "after": args.after.name,
                    **({"prelude": {"controller": args.pre_hold.name, "seconds": args.hold_seconds}}
                       if args.pre_hold else {}),
                    **({"contact": (CONTACT_CENTER + CONTACT_SPAN * np.tanh(incumbent[count:geometry_end])).tolist()}
                       if args.contact else {}),
                    **({"tip_path": (path_center + path_span * np.tanh(incumbent[geometry_end:])).tolist()}
                       if args.tip_path else {}),
                }
                write_checkpoint(args.output, latest)
            if args.archive_every and (generation == 1 or generation == args.generations
                                       or generation % args.archive_every == 0):
                archived = args.output.with_name(
                    f"{args.output.stem}-seed-{args.seed}-g{generation:04d}{args.output.suffix}")
                record = {**latest, "archived_at_generation": generation}
                if archived.exists():
                    if json.loads(archived.read_text(encoding="utf-8")) != record:
                        raise FileExistsError(f"An earlier training snapshot already exists: {archived}")
                else:
                    write_checkpoint(archived, record)
            elite = np.stack([candidates[i] for i in order[:max(4, args.population // 6)]])
            center = .22 * center + .78 * elite.mean(axis=0)
            spread = np.maximum(.04, .74 * spread + .26 * elite.std(axis=0))
            if generation == 1 or generation % 5 == 0 or generation == args.generations:
                print(f"Step {len(route) + 3} | generation {generation}/{args.generations} | "
                      f"strict {best[0]} relaxed {best[1]} | score {best[2]:.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "verify"))
    options(parser)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--after", type=Path)
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--pre-hold", type=Path, help="feedback hold before the new swing")
    parser.add_argument("--hold-seconds", type=float, default=.60)
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 6))
    parser.add_argument("--generations", type=int, default=90)
    parser.add_argument("--archive-every", type=int, default=0, help="preserve generation snapshots beside the output")
    parser.add_argument("--population", type=int, default=28)
    parser.add_argument("--spread", type=float, default=.65)
    parser.add_argument("--seconds", type=float, default=2.25)
    parser.add_argument("--finish-balanced", action="store_true")
    parser.add_argument("--shove", type=float, default=0., help="apply 80 ms shoves during the final swing")
    parser.add_argument("--contact", action="store_true", help="fit coupled shoe-to-peg target projection")
    parser.add_argument("--tip-path", action="store_true", help="also fit the swing tip's clearance and inward travel")
    parser.add_argument("--reseat", action="store_true", help="learn a post-touchdown correction for a missed peg")
    parser.add_argument("--support-balance", action="store_true", help="learn feedback around the actually loaded support")
    parser.add_argument("--travel-weight", type=float, default=28.)
    parser.add_argument("--drift-weight", type=float, default=85.)
    parser.add_argument("--alignment-weight", type=float, default=18.)
    parser.add_argument("--target-advance", type=float)
    parser.add_argument("--target-lead", type=float)
    parser.add_argument("--target-width", type=float, help="preferred lateral separation of the tips in metres")
    parser.add_argument("--target-yaw", type=float, help="preferred torso heading in radians")
    args = parser.parse_args()
    if args.mode == "train" and (args.after is None or args.output.parent.resolve() != args.after.parent.resolve()):
        parser.error("training needs a prefix checkpoint beside the output file")
    if args.tip_path and not args.contact:
        parser.error("--tip-path requires --contact")
    if args.reseat and not args.tip_path:
        parser.error("--reseat requires --tip-path")
    if args.support_balance and not args.reseat:
        parser.error("--support-balance requires --reseat")
    if args.pre_hold and (args.pre_hold.parent.resolve() != args.output.parent.resolve()
                          or not np.isfinite(args.hold_seconds) or args.hold_seconds < .25):
        parser.error("--pre-hold must be beside the output and run for at least 0.25 s")
    if (args.variations < 0 or args.archive_every < 0 or args.strength < 0 or not 0 <= args.grip < 1
            or min(args.workers, args.generations) < 1 or args.population < 6
            or not np.isfinite(args.seconds) or args.seconds < 1.5
            or not np.isfinite(args.spread) or args.spread <= 0
            or any(not np.isfinite(value) or value <= 0 for value in (
                args.travel_weight, args.drift_weight, args.alignment_weight))
            or any(value is not None and not np.isfinite(value) for value in (
                args.target_advance, args.target_lead, args.target_width, args.target_yaw))
            or (args.target_width is not None and args.target_width < 0)
            or not np.isfinite(args.shove) or args.shove < 0):
        parser.error("invalid training or fixture configuration")
    if args.mode == "train":
        fit(args)
    else:
        print(json.dumps(verify(args, args.output), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
