"""Choose bounded stilt controls by simulating candidate landings from the live state."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np

from balance_lab import Trial, starts
from benchmark_balance import get_policy
from contact_swing import CONTACT_CENTER, CONTACT_SPAN, contact_parameters, create_motion, tip_path_parameters
from recovery import Start, write_checkpoint
from reference_swing import CENTER as TRACK_CENTER, SPAN as TRACK_SPAN, ReferenceSwing
from sequence_lab import options, swing_score
from third_step import FREE_CENTER, FREE_SETTINGS, FREE_SPAN, SwingMotion, read_checkpoint
from touchdown import Touchdown
from walk_curriculum import load_tuning
from walk_handoff import BridgeChain, EXPANDED, unpack


FORMAT = "takeuma-landing-planner-v1"
STATE = mujoco.mjtState.mjSTATE_INTEGRATION
RUNTIME = None


@dataclass
class Landing:
    state: np.ndarray
    steps: tuple
    row: dict
    features: np.ndarray
    merit: float


def load_library(path):
    library = json.loads(path.read_text(encoding="utf-8"))
    if library.get("format") != FORMAT or not all(library.get(str(step)) for step in (2, 3, 4)):
        raise ValueError("The landing library needs candidates for steps two, three, and four")
    return library


def make_library(output, second, third, fourth, second_swings=()):
    bank = {"format": FORMAT, "2": [], "3": [], "4": []}
    for path in second:
        _, bridge, feedback, launch = unpack(path)
        bank["2"].append({"name": path.stem, "bridge": np.pad(bridge, (0, EXPANDED - len(bridge))).tolist(),
                          "feedback": feedback.tolist(), "launch": launch.tolist()})
    for stage, paths in (("2", second_swings), ("3", third), ("4", fourth)):
        for path in paths:
            policy = read_checkpoint(path)
            bank[stage].append({"name": path.stem, "seconds": policy["horizon_s"],
                                "values": [policy["settings"].get(key, default if i < 19 else 0.)
                                           for i, (key, default) in enumerate(zip(FREE_SETTINGS, FREE_CENTER))],
                                **{key: policy[key] for key in ("contact", "tip_path") if key in policy}})
    write_checkpoint(output, bank)


def add_references(library, paths, output):
    references = library.setdefault("references", {})
    for path in paths:
        source = json.loads(path.read_text(encoding="utf-8"))
        if source.get("format") != "takeuma-reference-swing-v1":
            raise ValueError(f"Invalid measured trajectory: {path.name}")
        for stage, reference in source["steps"].items():
            if stage not in ("2", "3", "4"):
                continue
            name = f"{path.stem}-{stage}"
            references[name] = reference
            library[stage].append({"name": name, "reference": name, "seconds": reference["seconds"],
                                   "values": FREE_CENTER.tolist(), "tracking": TRACK_CENTER.tolist()})
    write_checkpoint(output, library)


def snapshot(chain):
    state = np.empty(mujoco.mj_stateSize(chain.model, STATE))
    mujoco.mj_getState(chain.model, chain.data, state, STATE)
    return state


def restore(chain, state, forward=False):
    mujoco.mj_setState(chain.model, chain.data, state, STATE)
    if forward:
        mujoco.mj_forward(chain.model, chain.data)


def configure_second(chain, policy):
    chain.matrix = np.asarray(policy["launch"])
    chain.feedback = np.asarray(policy["feedback"])
    chain.bridge = np.asarray(policy["bridge"])


def pose(chain):
    data, robot = chain.data, chain.robot
    tips = data.geom_xpos[robot.tip_ids, :2]
    relative = data.xpos[robot.rider, :2] - tips.mean(axis=0)
    xmat = data.xmat[robot.rider].reshape(3, 3)
    q = data.qpos[7:]
    return np.r_[np.diff(tips, axis=0).ravel() / .08, relative / .10, xmat[:2, 2] / .20,
                 data.qvel[:2] / .22, data.qvel[3:5] / .8, q / .65, data.ctrl / .85]


def settling_score(row, final, settle_final=False):
    vx, vy = row["com_velocity_m_s"]
    gap = row["capture_distance_m"]
    if final and not settle_final:
        return .35 * row["score"] + 2.5 * min(.45, row["final_mounted_s"]) - 30 * row["drift_m"]
    penalty = 22 * min(.6, gap) + 6 * min(.75, abs(vx - .025)) + 4 * min(.8, abs(vy))
    return 10 * row.get("handoff_ready", False) - penalty if final else -penalty


class Planner:
    def __init__(self, args, controller, tuning, library, trial):
        self.args, self.tuning, self.library = args, tuning, library
        self.branch = BridgeChain(args.baseline, controller, trial, np.asarray(library["2"][0]["launch"]))
        self.motions = {step: SwingMotion(self.branch, tuning, swing=step % 2) for step in (2, 3, 4)}
        self.contact_motions = {step: create_motion(self.branch, tuning, step % 2, CONTACT_CENTER)
                                for step in (2, 3, 4)}
        self.reference_motions = {}
        self.rng = np.random.default_rng(args.search_seed)
        self.attempts = [0, 0, 0]
        self.best_failed = [None, None, None]

    def shortlist(self, stage, observation):
        bank = self.library[str(stage)]
        candidates = [entry for entry in bank if "prototype_pose" not in entry]
        learned = [entry for entry in bank if "prototype_pose" in entry]
        learned.sort(key=lambda policy: np.linalg.norm(observation - policy["prototype_pose"]))
        return [*learned[:self.args.neighbors], *candidates]

    def sample(self, stage, bank, initial=None, count=0, spread=.42):
        if initial is None:
            yield from bank
        for i in range(count):
            source = initial if initial is not None else bank[i % len(bank)]
            if stage == 2 and "values" not in source:
                bridge = np.asarray(source["bridge"])
                noise = self.rng.normal(0, spread, EXPANDED)
                yield {**source, "bridge": np.clip(bridge + noise, -3.5, 3.5).tolist()}
            elif "reference" in source:
                raw = np.arctanh(np.clip((np.asarray(source["tracking"]) - TRACK_CENTER) / TRACK_SPAN,
                                         -.995, .995))
                proposed = TRACK_CENTER + TRACK_SPAN * np.tanh(raw + self.rng.normal(0, spread, len(raw)))
                seconds = source["seconds"] + self.rng.choice([-.18, -.08, 0, .08, .17])
                yield {**source, "tracking": proposed.tolist(), "seconds": float(np.clip(seconds, 1.55, 2.55))}
            else:
                values = np.asarray(source["values"])
                unit = np.arctanh(np.clip((values - FREE_CENTER) / FREE_SPAN, -.995, .995))
                noise = self.rng.normal(0, spread, len(values))
                seconds = source["seconds"] + self.rng.choice([-.22, -.10, 0, 0, .13])
                v = FREE_CENTER + FREE_SPAN * np.tanh(unit + noise)
                geometry = source.get("contact")
                if self.args.contact_search and (geometry is not None or i % 3 != 0):
                    dimensions = len(CONTACT_CENTER) if self.args.clearance_search else 11
                    center, scale = CONTACT_CENTER[:dimensions], CONTACT_SPAN[:dimensions]
                    prior = contact_parameters(geometry)[:dimensions] if geometry is not None else center
                    p = np.arctanh(np.clip((prior - center) / scale, -.995, .995))
                    offset = scale * np.tanh(p + self.rng.normal(0, spread, len(p)))
                    geometry = (center + offset).tolist()
                yield {**source, "values": v.tolist(), "seconds": float(np.clip(seconds, 1.55, 2.55)),
                       **({"contact": geometry} if geometry is not None else {})}

    def make_motion(self, chain, stage, policy):
        if "reference" in policy:
            name = policy["reference"]
            reference = self.library["references"][name]
            parameters = np.asarray(policy["tracking"])
            if chain is not self.branch:
                return ReferenceSwing(chain, self.tuning, stage % 2, reference, parameters)
            key = stage, name
            if key not in self.reference_motions:
                self.reference_motions[key] = ReferenceSwing(chain, self.tuning, stage % 2, reference, parameters)
            motion = self.reference_motions[key]
            motion.parameters = parameters
            motion.contact[[0, 3]] = parameters[6:]
            return motion
        if chain is not self.branch:
            return create_motion(chain, self.tuning, stage % 2, policy.get("contact"), policy.get("tip_path"))
        if "contact" not in policy:
            return self.motions[stage]
        motion = self.contact_motions[stage]
        motion.contact = contact_parameters(policy["contact"])
        path = policy.get("tip_path")
        motion.tip_path = None if path is None else tip_path_parameters(path)
        return motion

    def run_swing(self, node, stage, policy):
        motion = self.make_motion(self.branch, stage, policy)
        duration = policy["seconds"]
        if self.args.flexible_end:
            mujoco.mj_forward(self.branch.model, self.branch.data)
        gate = Touchdown(motion, duration) if self.args.flexible_end else None
        row = motion.walk(policy["values"], duration, gate.observe if gate else None)
        if gate and gate.best and abs(gate.best[1] - duration) > .001:
            restore(self.branch, node.state)
            candidate = motion.walk(policy["values"], gate.best[1])
            if candidate["strict"]:
                return candidate, {**policy, "seconds": gate.best[1]}
            restore(self.branch, node.state)
            row = motion.walk(policy["values"], duration)
        return row, policy

    def run_stage(self, node, stage, policy, controls):
        branch = self.branch
        restore(branch, node.state, forward=stage == 2)
        self.attempts[stage - 2] += 1
        if stage == 2 and "values" not in policy:
            configure_second(branch, policy)
            row = branch.continue_step(*controls)
            row["strict"] = row["passed"]
            row["drift_m"] = row["support_drift_m"]
            row["advance_m"] = row["second_tip_advance_m"]
            row["lift_m"] = row["second_tip_lift_m"]
            row["single_support_s"] = row["right_only_support_s"]
            row["relaxed"] = False
        else:
            row, policy = self.run_swing(node, stage, policy)
        if not row["strict"]:
            value = swing_score(row, alignment_weight=18 if self.args.clearance_search else 0) if (
                stage != 2 or "values" in policy) else (
                row["score"] + 12 * min(.11, row["advance_m"]) + 10 * min(.06, row["lift_m"])
                - 45 * max(0., row["drift_m"] - .02))
            previous = self.best_failed[stage - 2]
            if previous is None or value > previous[0]:
                self.best_failed[stage - 2] = (value, row)
            return None, value
        ending_pose = pose(branch)
        prototypes = [entry["prototype_pose"] for entry in self.library.get(str(stage + 1), ())
                      if "prototype_pose" in entry]
        mismatch = min((np.linalg.norm(ending_pose - p) for p in prototypes), default=0.)
        merit = settling_score(row, stage == self.args.max_step, self.args.settle_final) + .03 * node.merit
        merit -= self.args.pose_weight * mismatch
        coords = branch.data.geom_xpos[branch.robot.tip_ids, :2]
        posture = branch.data.qpos[3:7]
        features = np.r_[np.diff(coords, axis=0).ravel() / .040, posture / .04,
                         np.asarray(row["com_velocity_m_s"]) / .10, row["capture_distance_m"] / .035]
        selection_score = merit + (60 if self.args.pose_weight else 20)
        return Landing(snapshot(branch), (*node.steps, policy), row, features, merit), selection_score

    def expand(self, active, stage, controls):
        accepted = []
        final = stage == self.args.max_step
        for node in active:
            restore(self.branch, node.state, forward=True)
            bank = self.shortlist(stage, pose(self.branch))
            scored = []
            for policy in self.sample(stage, bank, count=self.args.draws):
                child, value = self.run_stage(node, stage, policy, controls)
                scored.append((value, policy))
                if child is not None:
                    accepted.append(child)
            for generation in range(self.args.rounds if self.args.refine else 0):
                scored.sort(key=lambda row: row[0], reverse=True)
                elite = scored[:self.args.refine_seeds]
                for _, policy in elite:
                    spread = (.31 if stage == 2 else .42) * .87**generation
                    for attempt in self.sample(stage, bank, policy, self.args.refine, spread):
                        child, value = self.run_stage(node, stage, attempt, controls)
                        scored.append((value, attempt))
                        if child is not None:
                            accepted.append(child)
                if final and self.completed_terminal(accepted):
                    break
            if final and self.completed_terminal(accepted):
                break
        accepted.sort(key=lambda row: row.merit, reverse=True)
        beam = []
        for item in accepted:
            if all(np.linalg.norm(item.features - used.features) > self.args.diversity for used in beam):
                beam.append(item)
            if len(beam) == self.args.beam:
                break
        return beam

    def completed_terminal(self, accepted):
        if not self.args.settle_final:
            return bool(accepted)
        return any(node.row.get("handoff_ready", False) for node in accepted)

    def plan(self, chain, controls=(), first_stage=2):
        model = self.branch.model
        if not self.args.nominal_model:
            model.geom_friction[:] = chain.model.geom_friction
            model.actuator_forcerange[:] = chain.model.actuator_forcerange
        root = Landing(snapshot(chain), (), {}, np.empty(0), 0.)
        active = [root]
        for stage in range(first_stage, self.args.max_step + 1):
            next_beam = self.expand(active, stage, controls)
            if not next_beam:
                break
            active = next_beam
        return active[0].steps


class PlannedChain(BridgeChain):
    def __init__(self, baseline, controller, trial, planner, prescribed=None):
        super().__init__(baseline, controller, trial, np.asarray(planner.library["2"][0]["launch"]))
        self.planner, self.route = planner, ()
        self.prescribed = prescribed
        self.seconds_to_plan = 0.
        self.entry_poses = []

    def continue_step(self, *controls, observer=None):
        self.entry_poses.append(pose(self).round(6).tolist())
        start = perf_counter()
        self.route = self.planner.plan(self, controls) if self.prescribed is None else self.prescribed
        self.seconds_to_plan = perf_counter() - start
        chosen = self.route[0] if self.route else self.planner.library["2"][0]
        if not self.route:
            self.route = (chosen,)
        if "values" in chosen:
            motion = self.planner.make_motion(self, 2, chosen)
            def second_frame(chain, phase):
                observer(chain, "left")
            row = motion.walk(chosen["values"], chosen["seconds"], second_frame if observer else None)
            return {**row, "passed": row["strict"], "second_tip_advance_m": row["advance_m"],
                    "second_tip_lift_m": row["lift_m"], "support_drift_m": row["drift_m"]}
        configure_second(self, chosen)
        return super().continue_step(*controls, observer=observer)


def run(args, controller, tuning, library, trial, observer=None, prescribed=None):
    planner = Planner(args, controller, tuning, library, trial)
    live = PlannedChain(args.baseline, controller, trial, planner, prescribed)

    def first_frame(chain, stage):
        observer(1 if stage == "right" else 2, chain)

    prefix = live.verify(tuning, observer=first_frame if observer else None)
    later, executed = [], list(live.route[:1])
    if prefix["passed"]:
        queued = list(live.route[1:])
        upper = len(live.route) + 2 if prescribed is not None else args.max_step + 1
        for stage in range(3, upper):
            if prescribed is None and args.replan:
                began = perf_counter()
                proposed = planner.plan(live, first_stage=stage)
                live.seconds_to_plan += perf_counter() - began
                if proposed:
                    queued = list(proposed)
            if not queued:
                break
            policy = queued.pop(0)
            executed.append(policy)
            live.entry_poses.append(pose(live).round(6).tolist())
            motion = planner.make_motion(live, stage, policy)
            def frame(chain, phase):
                observer(stage, chain)
            row = motion.walk(policy["values"], policy["seconds"], frame if observer else None)
            later.append(row)
            if not row["strict"]:
                break
    return {"start": trial.case.__dict__, "grip_scale": trial.friction_scale, "first_two": prefix,
            "later": later, "route": executed,
            "entry_poses": live.entry_poses,
            "attempts": planner.attempts, "planning_s": round(live.seconds_to_plan, 3),
            "failed_candidates": [entry[1] if entry else None for entry in planner.best_failed]}


def worker(args, library):
    global RUNTIME
    RUNTIME = args, get_policy(args.first), load_tuning(args.tuning), library


def run_case(trial):
    return run(*RUNTIME, trial)


def benchmark(args, library):
    trials = tuple(starts(args.seed, args.variations, args.strength, args.grip))
    if args.workers == 1:
        worker(args, library)
        cases = list(map(run_case, trials))
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=worker, initargs=(args, library)) as pool:
            cases = list(pool.map(run_case, trials))
    counts = [sum(row["first_two"]["first_step"]["at_second_launch"] for row in cases),
              sum(row["first_two"]["passed"] for row in cases)]
    counts += [sum(len(row["later"]) > i and row["later"][i]["strict"] for row in cases)
               for i in range(args.max_step - 2)]
    settled = [sum(len(row["later"]) > i and row["later"][i]["handoff_ready"] for row in cases)
               for i in range(args.max_step - 2)]
    summary = {"seed": args.seed, "total": len(cases), "passes_by_step": counts,
               "nominal_model": args.nominal_model, "draws": args.draws, "refine": args.refine,
               "rounds": args.rounds, "beam": args.beam, "neighbors": args.neighbors,
               "pose_weight": args.pose_weight,
               "replan": args.replan,
               "settle_final": args.settle_final,
               "contact_search": args.contact_search, "flexible_end": args.flexible_end,
               "clearance_search": args.clearance_search,
               "attempts": np.sum([row["attempts"] for row in cases], axis=0).tolist()}
    summary["settled_from_third"] = settled
    if args.output:
        write_checkpoint(args.output, {**summary, "cases": cases})
    print(json.dumps(summary, indent=2), flush=True)


def fit_library(args, library):
    controller = get_policy(args.first)
    tuning = load_tuning(args.tuning)
    precedents = {stage: [] for stage in (2, 3, 4)}
    for source in args.reports:
        report = json.loads(source.read_text(encoding="utf-8-sig"))
        for old in report["cases"]:
            if not old["route"] or not old["first_two"]["passed"]:
                continue
            trial = Trial(Start(**old["start"]), old["grip_scale"])
            row = old if "entry_poses" in old else run(args, controller, tuning, library, trial, prescribed=old["route"])
            if not row["first_two"]["passed"]:
                continue
            strict = 1 + sum(part["strict"] for part in row["later"])
            for stage, (policy, observed) in enumerate(zip(row["route"], row["entry_poses"]), 2):
                if stage > strict + 1:
                    break
                candidate = {**policy, "prototype_pose": observed, "name": f"{source.stem}-{stage}-{len(precedents[stage])}"}
                precedents[stage].append((strict, candidate))
    counts = {}
    for stage, candidates in precedents.items():
        candidates.sort(key=lambda record: record[0], reverse=True)
        selected = []
        for _, entry in candidates:
            if selected and min(np.linalg.norm(np.asarray(entry["prototype_pose"]) - other["prototype_pose"])
                                for other in selected) < .20:
                continue
            selected.append(entry)
            if len(selected) == args.keep:
                break
        library[str(stage)].extend(selected)
        counts[stage] = len(selected)
    write_checkpoint(args.output, library)
    print(json.dumps({"training_reports": [p.name for p in args.reports], "added_by_step": counts}))


def parameters(parser):
    options(parser)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-step", type=int, choices=(2, 3, 4), default=4)
    parser.add_argument("--draws", type=int, default=18)
    parser.add_argument("--refine", type=int, default=12)
    parser.add_argument("--refine-seeds", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--search-seed", type=int, default=869_443)
    parser.add_argument("--beam", type=int, default=3)
    parser.add_argument("--diversity", type=float, default=.68)
    parser.add_argument("--neighbors", type=int, default=7)
    parser.add_argument("--pose-weight", type=float, default=0.)
    parser.add_argument("--nominal-model", action="store_true")
    parser.add_argument("--replan", action="store_true", help="forecast again from the measured state after each landing")
    parser.add_argument("--settle-final", action="store_true", help="keep searching for low momentum at the last landing")
    parser.add_argument("--contact-search", action="store_true")
    parser.add_argument("--clearance-search", action="store_true", help="also tune sole clearance and the reach brake")
    parser.add_argument("--flexible-end", action="store_true", help="choose a loaded landing within the swing")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    make = modes.add_parser("make")
    make.add_argument("library", type=Path)
    for stage in ("second", "third", "fourth"):
        make.add_argument(f"--{stage}", type=Path, nargs="+", required=True)
    make.add_argument("--second-swings", type=Path, nargs="*", default=())
    verify = modes.add_parser("verify")
    verify.add_argument("library", type=Path)
    verify.add_argument("--output", type=Path)
    parameters(verify)
    extend = modes.add_parser("references")
    extend.add_argument("library", type=Path)
    extend.add_argument("output", type=Path)
    extend.add_argument("references", type=Path, nargs="+")
    learn = modes.add_parser("learn")
    learn.add_argument("library", type=Path)
    learn.add_argument("output", type=Path)
    learn.add_argument("reports", type=Path, nargs="+")
    learn.add_argument("--keep", type=int, default=32)
    parameters(learn)
    args = parser.parse_args()
    if args.mode == "make":
        make_library(args.library, args.second, args.third, args.fourth, args.second_swings)
    elif args.mode == "references":
        add_references(load_library(args.library), args.references, args.output)
    elif args.mode == "learn":
        if args.keep < 1:
            parser.error("keep needs to be positive")
        fit_library(args, load_library(args.library))
    else:
        if (min(args.workers, args.beam, args.refine_seeds) < 1 or min(
                args.draws, args.refine, args.variations, args.rounds, args.neighbors) < 0
                or not np.isfinite(args.pose_weight) or args.pose_weight < 0):
            parser.error("invalid candidate or trial count")
        benchmark(args, load_library(args.library))


if __name__ == "__main__":
    main()
