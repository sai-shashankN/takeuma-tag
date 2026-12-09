"""Choose and replay successive swings with one landing-to-landing controller."""

import argparse
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter

import numpy as np

from balance_lab import Trial
from contact_swing import (CONTACT_CENTER, CONTACT_SPAN, PATH_CENTER, PATH_SPAN, RESEAT_CENTER, RESEAT_SPAN,
                           SUPPORT_CENTER, SUPPORT_SPAN,
                           contact_parameters, create_motion, tip_path_parameters)
from landing_planner import restore, snapshot
from recovery import Start, write_checkpoint
from sequence_lab import create_chain, lineage, options, play, swing_score
from third_step import FORMAT, FREE_CENTER, FREE_SETTINGS, FREE_SPAN
from touchdown import Touchdown
from walk_curriculum import load_tuning


@dataclass(frozen=True)
class Policy:
    name: str
    values: np.ndarray
    contact: np.ndarray | None
    path: np.ndarray | None
    seconds: float
    side: int


def load_policies(paths):
    bank = {}
    for path in paths:
        for number, (entry, row) in enumerate(lineage(path), 3):
            if entry in bank:
                continue
            settings = row["settings"]
            values = np.array([settings.get(key, default if i < 19 else 0.)
                               for i, (key, default) in enumerate(zip(FREE_SETTINGS, FREE_CENTER))])
            contact = contact_parameters(row["contact"]) if "contact" in row else None
            tip_path = tip_path_parameters(row["tip_path"]) if "tip_path" in row else None
            bank[entry] = Policy(entry.stem, values, contact, tip_path, row["horizon_s"], number % 2)
    return list(bank.values())


def perturb(values, center, spans, rng, spread):
    scaled = np.arctanh(np.clip((values - center) / spans, -.995, .995))
    return center + spans * np.tanh(scaled + rng.normal(0., spread, len(center)))


def orient(policy, side):
    if policy.side == side:
        return policy
    path = None if policy.path is None else policy.path.copy()
    if path is not None:
        path[7:9] *= -1
    return replace(policy, side=side, path=path)


class RollingController:
    def __init__(self, args, tuning, live, branch, bank):
        self.args, self.tuning, self.bank = args, tuning, bank
        self.branch = branch
        self.branch.model.geom_friction[:] = live.model.geom_friction
        self.branch.model.actuator_forcerange[:] = live.model.actuator_forcerange
        self.motions = {side: create_motion(branch, tuning, side) for side in (0, 1)}
        self.contacts = {side: create_motion(branch, tuning, side, CONTACT_CENTER) for side in (0, 1)}
        self.rng = np.random.default_rng(args.seed)

    def mutate(self, source, spread):
        contact = source.contact if source.contact is not None else CONTACT_CENTER
        path = source.path if source.path is not None else PATH_CENTER
        bounds = {len(PATH_CENTER): (PATH_CENTER, PATH_SPAN), len(RESEAT_CENTER): (RESEAT_CENTER, RESEAT_SPAN),
                  len(SUPPORT_CENTER): (SUPPORT_CENTER, SUPPORT_SPAN)}
        center, span = bounds[len(path)]
        return replace(
            source,
            values=perturb(source.values, FREE_CENTER, FREE_SPAN, self.rng, spread),
            contact=perturb(contact, CONTACT_CENTER, CONTACT_SPAN, self.rng, spread),
            path=perturb(path, center, span, self.rng, spread),
            seconds=float(np.clip(source.seconds + self.rng.normal(0., .32 * spread), 1.38, 2.62)),
        )

    def forecast(self, state, side, policy):
        motion = self.motions[side] if policy.contact is None else self.contacts[side]
        if policy.contact is not None:
            motion.contact, motion.tip_path = policy.contact, policy.path
        restore(self.branch, state, forward=True)
        gate = Touchdown(motion, policy.seconds) if self.args.adaptive_end else None
        row = motion.walk(policy.values, policy.seconds, gate.observe if gate else None)
        if gate and gate.best and abs(gate.best[1] - policy.seconds) > .001:
            restore(self.branch, state)
            earlier = motion.walk(policy.values, gate.best[1])
            if earlier["strict"]:
                row, policy = earlier, replace(policy, seconds=gate.best[1])
            else:
                restore(self.branch, state)
                row = motion.walk(policy.values, policy.seconds)
        tips = self.branch.data.geom_xpos[self.branch.robot.tip_ids, :2]
        width = abs(tips[1, 1] - tips[0, 1])
        lead = tips[side, 0] - tips[1 - side, 0]
        rating = swing_score(row, balanced=True, travel_weight=39, drift_weight=240)
        rating -= 12 * max(0., width - .30) + 9 * max(0., .075 - lead)
        rank = row["strict"], row["handoff_ready"], rating
        return (rank, policy, {**row, "stance_width_m": round(float(width), 4),
                                "swing_lead_m": round(float(lead), 4)},
                snapshot(self.branch) if row["strict"] else None)

    def choose(self, live, side):
        return self.choose_from(snapshot(live), side, self.args.rounds)

    def choose_from(self, state, side, rounds):
        bank = [orient(action, side) for action in sorted(self.bank, key=lambda action: action.side != side)]
        outcomes = [self.forecast(state, side, action) for action in bank]
        trials = len(outcomes)
        for generation in range(rounds):
            outcomes.sort(key=lambda row: row[0], reverse=True)
            if outcomes[0][0][:2] == (True, True) and generation >= self.args.minimum_rounds:
                break
            parents = [row[1] for row in outcomes[:self.args.elites]]
            spread = max(.12, self.args.spread * .83**generation)
            children = [self.mutate(parents[i % len(parents)], spread) for i in range(self.args.population)]
            outcomes = outcomes[:self.args.elites] + [self.forecast(state, side, child) for child in children]
            trials += len(children)
        outcomes.sort(key=lambda row: row[0], reverse=True)
        if self.args.lookahead and any(outcome[0][0] for outcome in outcomes):
            winners = [outcome for outcome in outcomes if outcome[0][0]]
            if self.args.require_settled:
                winners = [outcome for outcome in winners if outcome[0][1]]
            if winners:
                return self.look_past(winners[:self.args.elites], side, trials)
        rank, action, row, _ = outcomes[0]
        return (rank, action, row), trials

    def look_for_hold(self, live, side):
        from standing_handoff import hold, read_controller

        state = snapshot(live)
        trials = 0
        for file in self.args.holds:
            weights, transfer, ramp = read_controller(file)
            for duration in self.args.hold_seconds:
                restore(self.branch, state)
                landing = hold(self.branch, weights, duration, transfer=transfer, ramp=ramp)
                if not landing["passed"]:
                    continue
                candidate, attempts = self.choose_from(snapshot(self.branch), side, self.args.recovery_rounds)
                trials += attempts
                if self.accepts(candidate[0]):
                    return candidate, {"controller": file, "seconds": duration, "forecast": landing}, trials
        return None, None, trials

    def accepts(self, rank):
        return rank[0] and (not self.args.require_settled or rank[1])

    def look_past(self, winners, side, trials):
        bank = [orient(action, 1 - side) for action in self.bank]
        alternatives = []
        for current in winners:
            state = current[3]
            next_actions = [*bank, *(self.mutate(bank[i % len(bank)], self.args.spread * .67)
                                     for i in range(self.args.lookahead))]
            next_result = max((self.forecast(state, 1 - side, action) for action in next_actions),
                              key=lambda item: item[0])
            trials += len(next_actions)
            alternatives.append((next_result[0], current))
        _, (rank, action, row, _) = max(alternatives, key=lambda item: (item[0], item[1][0]))
        return (rank, action, row), trials


def save_policy(directory, tag, prefix, number, policy, result, prelude=None):
    path = directory / f"{tag}-step-{number}.json"
    if path.exists():
        raise FileExistsError(path)
    previous = prefix[-1][0]
    original = prefix[0][1]
    write_checkpoint(path, {
        "format": FORMAT, "after": previous.name, "feedback": original.get("feedback"),
        "first": original.get("first"), "tuning": original.get("tuning"),
        "horizon_s": policy.seconds, "settings": dict(zip(FREE_SETTINGS, policy.values.tolist())),
        **({"contact": policy.contact.tolist()} if policy.contact is not None else {}),
        **({"tip_path": policy.path.tolist()} if policy.path is not None else {}),
        **({"prelude": {"controller": prelude["controller"].name, "seconds": prelude["seconds"]}} if prelude else {}),
        "nominal": result, "selected_from": policy.name,
    })
    return path


def walk(args):
    tuning = load_tuning(args.tuning)
    prefix = lineage(args.start)
    bank = load_policies([args.start, *args.library])
    trial = Trial(Start("nominal", args.velocity_x, args.velocity_y, 0., args.motor_scale), args.grip_scale)
    past, live = play(args, tuning, prefix, trial)
    branch = create_chain(args, *prefix[0], trial)
    search = RollingController(args, tuning, live, branch, bank)
    rows = []
    halt = "prefix failed"
    if past["passed"]:
        halt = "requested step count reached"
        for number in range(len(prefix) + 3, len(prefix) + 3 + args.steps):
            begin = perf_counter()
            (rank, action, prediction), attempts = search.choose(live, number % 2)
            prelude = None
            if not search.accepts(rank) and args.holds:
                recovered, prelude, extra = search.look_for_hold(live, number % 2)
                attempts += extra
                if recovered is not None:
                    rank, action, prediction = recovered
            seconds = round(perf_counter() - begin, 3)
            row = {"step": number, "template": action.name, "planning_s": seconds,
                   "attempts": attempts, "forecast": prediction, "live": None}
            rows.append(row)
            if not search.accepts(rank):
                halt = "no sufficiently stable next swing within search budget"
                print(f"Step {number}: no qualifying forecast after {attempts} rollouts", flush=True)
                break
            if prelude:
                from standing_handoff import hold, read_controller

                weights, transfer, ramp = read_controller(prelude["controller"])
                planned = hold(live, weights, prelude["seconds"], transfer=transfer, ramp=ramp)
                row["standing_handoff"] = {"controller": prelude["controller"].name,
                                           "forecast": prelude["forecast"], "live": planned}
                if not planned["passed"]:
                    halt = "standing handoff failed live verification"
                    break
            motion = create_motion(live, tuning, number % 2, action.contact, action.path)
            tested = motion.walk(action.values, action.seconds)
            row["live"] = tested
            print(f"Step {number}: {tested['advance_m'] * 1000:.0f} mm advance, "
                  f"{tested['drift_m'] * 1000:.1f} mm drift, strict {tested['strict']} "
                  f"after {attempts} rollouts in {seconds:.1f} s", flush=True)
            if not tested["strict"] or args.require_settled and not tested["handoff_ready"]:
                halt = "selected swing failed live verification"
                break
            if args.save:
                path = save_policy(args.start.parent, args.output.stem, prefix, number, action, tested, prelude)
                row["checkpoint"] = path.name
                prefix.append((path, {}))
    complete = sum(row["live"] is not None and row["live"]["strict"]
                   and (not args.require_settled or row["live"]["handoff_ready"]) for row in rows)
    write_checkpoint(args.output, {
        "prefix": args.start.name, "prefix_passed": past["passed"], "seed": args.seed,
        "settings": {"rounds": args.rounds, "population": args.population, "elites": args.elites,
                     "adaptive_end": args.adaptive_end, "minimum_rounds": args.minimum_rounds,
                     "require_settled": args.require_settled, "lookahead": args.lookahead},
        "requested_extra_steps": args.steps, "completed_extra_steps": complete,
        "end_s": round(float(live.data.time), 3), "halt": halt, "steps": rows,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options(parser, fixtures=False)
    parser.add_argument("--start", type=Path, required=True)
    parser.add_argument("--library", type=Path, nargs="*", default=())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--minimum-rounds", type=int, default=1)
    parser.add_argument("--population", type=int, default=26)
    parser.add_argument("--elites", type=int, default=4)
    parser.add_argument("--lookahead", type=int, default=0, help="extra forecasts for the swing after this one")
    parser.add_argument("--holds", type=Path, nargs="*", default=(), help="optional standing controllers for a recovery pause")
    parser.add_argument("--hold-seconds", type=float, nargs="+", default=[1.45, 2.20])
    parser.add_argument("--recovery-rounds", type=int, default=2)
    parser.add_argument("--spread", type=float, default=.64)
    parser.add_argument("--adaptive-end", action="store_true")
    parser.add_argument("--require-settled", action="store_true")
    parser.add_argument("--save", action="store_true", help="save verified new swings beside the start checkpoint")
    parser.add_argument("--velocity-x", type=float, default=0.)
    parser.add_argument("--velocity-y", type=float, default=0.)
    parser.add_argument("--motor-scale", type=float, default=1.)
    parser.add_argument("--grip-scale", type=float, default=1.)
    args = parser.parse_args()
    if (min(args.steps, args.rounds, args.population, args.elites) < 1
            or not 0 <= args.minimum_rounds <= args.rounds or min(args.lookahead, args.recovery_rounds) < 0
            or min(args.motor_scale, args.grip_scale, args.spread) <= 0
            or not np.isfinite([args.spread, args.motor_scale, args.grip_scale,
                                args.velocity_x, args.velocity_y, *args.hold_seconds]).all()
            or min(args.hold_seconds) < .25):
        parser.error("invalid search budget or start conditions")
    if args.save and any(path.parent.resolve() != args.start.parent.resolve() for path in args.holds):
        parser.error("save requires the standing checkpoints beside the initial walking checkpoint")
    walk(args)


if __name__ == "__main__":
    main()
