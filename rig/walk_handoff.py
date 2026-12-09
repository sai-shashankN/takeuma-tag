"""Learn a second landing that leaves the rider ready for another swing."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import os
from pathlib import Path
import time

import mujoco
import numpy as np

from benchmark_balance import get_policy
from gait_feedback import FeedbackChain, SHAPE, fixtures, load_feedback
from probe import smoothstep
from recovery import write_checkpoint
from walk_curriculum import FEATURE_COUNT, NAMES, ScenarioCache, decode, load_tuning, score


FORMAT = "takeuma-step-handoff-v1"
DIMENSIONS = 12
EXPANDED = DIMENSIONS + 2
WORKER = None


def capture_point(chain):
    robot, data = chain.robot, chain.data
    mujoco.mj_subtreeVel(chain.model, data)
    com = data.subtree_com[robot.rider]
    velocity = data.subtree_linvel[robot.rider, :2].copy()
    support = data.geom_xpos[robot.tip_ids, :2]
    projected = com[:2] + velocity * np.sqrt(max(.4, com[2]) / 9.81)
    line = support[1] - support[0]
    weight = np.clip((projected - support[0]) @ line / max(line @ line, 1e-7), 0, 1)
    error = projected - (support[0] + weight * line)
    return error, velocity


class BridgeChain(FeedbackChain):
    def __init__(self, baseline, controller, trial, matrix, feedback=None, bridge=None, push=None):
        super().__init__(baseline, controller, trial, matrix, feedback, push)
        self.bridge = bridge if bridge is not None else np.zeros(DIMENSIONS)

    def continue_step(self, tempo, roll_gain, swing_gain, fore, lean, knee, elbow, observer=None):
        self.bridge_active = bool(np.any(self.bridge))
        self.terminal_error = np.zeros(2)
        self.terminal_velocity = np.zeros(2)
        self.correction = np.tanh(self.bridge)
        if len(self.correction) == EXPANDED:
            swing_gain = max(.60, swing_gain + .60 * self.correction[DIMENSIONS])
            tempo = max(.65, tempo + .16 * self.correction[DIMENSIONS + 1])
        result = super().continue_step(tempo, roll_gain, swing_gain, fore, lean, knee, elbow, observer)
        error, velocity = capture_point(self)
        distance = float(np.linalg.norm(error))
        ready = result["passed"] and distance <= .045 and -.065 <= velocity[0] <= .21
        result.update({
            "capture_distance_m": round(distance, 4),
            "com_velocity_m_s": velocity.round(4).tolist(),
            "ready_for_third": bool(ready),
        })
        return result

    def controls(self, base, phase, roll_gain, swing_gain, settle):
        super().controls(base, phase, roll_gain, swing_gain, settle)
        if not self.bridge_active:
            return
        t = (self.feedback_tick - 1) * self.dt
        early = smoothstep((t - .31) / .32) * (1 - smoothstep((t - 1.09) / .41))
        middle = smoothstep((t - .57) / .32) * (1 - smoothstep((t - 1.39) / .36))
        late = smoothstep((t - 1.16) / .40)
        if (self.feedback_tick - 1) % self.sample_ticks == 0:
            self.terminal_error, self.terminal_velocity = capture_point(self)
        h, reach, elbow_r, wrist_r, sway, pitch, elbow_l, foot, gain_x, gain_v, roll, elbows = (
            self.correction[:DIMENSIONS]
        )
        robot, ctrl = self.robot, self.data.ctrl
        ids = robot.ids
        inward = np.tanh(self.terminal_error[0] / .09)
        speed = np.tanh(self.terminal_velocity[0] / .28)
        hip = .33 * early * h + late * (.25 * pitch + .27 * gain_x * inward + .22 * gain_v * speed)
        shoulder = .30 * early * reach
        bend = np.array([.27 * late * elbow_l, .28 * middle * elbow_r]) + .14 * late * elbows
        lateral = .22 * middle * sway + .25 * late * roll
        ctrl[ids["hip_pitch"]] += hip
        ctrl[ids["ankle_pitch"]] += .23 * late * foot - hip
        ctrl[ids["shoulder_pitch"]] += shoulder - .50 * bend
        ctrl[ids["wrist_pitch"]] -= shoulder + .50 * bend
        ctrl[ids["wrist_pitch"][1]] += .26 * middle * wrist_r
        ctrl[ids["elbow"]] += bend
        ctrl[ids["hip_roll"]] += lateral
        ctrl[ids["ankle_roll"]] -= lateral
        np.clip(ctrl, robot.low, robot.high, out=ctrl)


def unpack(path):
    row = json.loads(Path(path).read_text(encoding="utf-8"))
    bridge = np.array(row["bridge"], dtype=float)
    feedback = np.array(row["feedback"], dtype=float)
    launch = np.array(row["launch"], dtype=float)
    if (row.get("format") != FORMAT or bridge.shape not in ((DIMENSIONS,), (EXPANDED,))
            or feedback.shape != SHAPE
            or launch.shape != (len(NAMES), FEATURE_COUNT)
            or not all(np.isfinite(item).all() for item in (bridge, feedback, launch))):
        raise ValueError("Invalid second landing checkpoint")
    return row, bridge, feedback, launch


class HandoffCache(ScenarioCache):
    def __init__(self, baseline, first, tuning, feedback, launch):
        factory = partial(BridgeChain, feedback=feedback, matrix=launch)
        super().__init__(baseline, first, tuning, factory)

    def rollout_bridge(self, case, bridge):
        chain = self.reset_at_launch(case.trial)
        if chain is None:
            return None
        chain.bridge = bridge
        chain.push = case.push
        return chain.continue_step(*self.targets)


def evaluate_set(cache, cases, bridge):
    rows = [cache.rollout_bridge(case, bridge) for case in cases]
    values = []
    for row in rows:
        if row is None:
            values.append(0.)
            continue
        vx, vy = row["com_velocity_m_s"]
        clearance = row["capture_distance_m"]
        penalty = min(3., 14 * clearance) + min(1.8, 3.8 * max(0., -vx)) + .30 * abs(vy)
        values.append(score(row) + 3.2 * row["ready_for_third"] - penalty)
    return (sum(row is not None and row["ready_for_third"] for row in rows),
            sum(row is not None and row["passed"] for row in rows),
            .72 * float(np.mean(values)) + .28 * min(values))


def worker_init(baseline, first, tuning, feedback, launch):
    global WORKER
    WORKER = HandoffCache(baseline, first, tuning, feedback, launch)


def fitness(job):
    vector, dataset = job
    return evaluate_set(WORKER, dataset, vector)


def train(args, tuning, chosen, feedback, launch):
    cache = HandoffCache(args.baseline, args.first, tuning, feedback, launch)
    validation = tuple(fixtures(args.seed + 29_891, 1 if args.nominal_only else 16,
                                args.strength, args.grip, 0.))
    train_set = tuple(fixtures(args.seed + 16_659, 1 if args.nominal_only else 26,
                               args.strength, args.grip, 0.))
    mean, winner = chosen.copy(), chosen.copy()
    best = evaluate_set(cache, validation, winner)
    spread = np.full(len(chosen), args.spread)
    now = time.perf_counter()
    rng = np.random.default_rng(args.seed)

    def save(generation):
        write_checkpoint(args.output, {
            "format": FORMAT, "generation": generation, "seed": args.seed,
            "first": args.first.name, "tuning": args.tuning.name,
            "strength_m_s": args.strength, "grip_fraction": args.grip,
            "nominal_only": args.nominal_only,
            "selection": list(best), "selection_total": len(validation),
            "bridge": winner.tolist(), "feedback": feedback.tolist(), "launch": launch.tolist(),
        })

    save(0)
    print(f"Handoff initial {best[0]} ready, {best[1]} placed / {len(validation)}", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=worker_init,
                             initargs=(args.baseline, args.first, tuning, feedback, launch)) as pool:
        for epoch in range(1, args.generations + 1):
            cases = train_set
            if not args.nominal_only:
                indices = rng.choice(len(train_set) - 1, args.batch - 1, replace=False) + 1
                cases = (train_set[0], *(train_set[i] for i in indices))
            candidates = [winner, mean, *np.clip(
                rng.normal(mean, spread, (args.population - 2, len(chosen))), -5, 5,
            )]
            ratings = list(pool.map(fitness, ((item, cases) for item in candidates)))
            ranked = sorted(range(len(ratings)), key=ratings.__getitem__, reverse=True)
            elite = np.stack([candidates[i] for i in ranked[:max(4, args.population // 6)]])
            mean = .22 * mean + .78 * elite.mean(axis=0)
            spread = np.maximum(.034, .72 * spread + .28 * elite.std(axis=0))
            for candidate in (candidates[ranked[0]], mean):
                result = evaluate_set(cache, validation, candidate)
                if result > best:
                    winner, best = candidate.copy(), result
                    save(epoch)
            if epoch == 1 or epoch % 5 == 0 or epoch == args.generations:
                print(f"Handoff {epoch}/{args.generations} | {best[0]} ready {best[1]} placed | "
                      f"{best[2]:.3f} | {time.perf_counter() - now:.1f} s", flush=True)


def verify(args, tuning, bridge, feedback, launch):
    rows = []
    controller = get_policy(args.first)
    for case in fixtures(args.seed, args.count, args.strength, args.grip, 0.):
        before = BridgeChain(args.baseline, controller, case.trial, launch, feedback).verify(tuning)
        after = BridgeChain(args.baseline, controller, case.trial, launch, feedback, bridge).verify(tuning)
        rows.append({"start": case.trial.case.__dict__, "without_bridge": before, "bridge": after})
    return {
        "seed": args.seed, "velocity_m_s": args.strength, "grip_fraction": args.grip,
        "cases": rows, "total": len(rows),
        "summary": {
            key: {
                "placed": sum(row[key]["passed"] for row in rows),
                "ready": sum(bool(row[key]["second_step"] and row[key]["second_step"]["ready_for_third"])
                             for row in rows),
            }
            for key in ("without_bridge", "bridge")
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "verify"))
    rig = Path(__file__).resolve().parent
    parser.add_argument("--first", type=Path, default=rig / "plant-profile.json")
    parser.add_argument("--baseline", type=Path, default=rig / "step-policy.json")
    parser.add_argument("--tuning", type=Path, default=rig / "chained-tune.json")
    parser.add_argument("--output", type=Path, default=rig / "handoff-experiment.json")
    parser.add_argument("--launch", type=Path)
    parser.add_argument("--feedback", type=Path)
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--retune-swing", action="store_true",
                        help="allow the handoff search to change swing reach and tempo")
    parser.add_argument("--nominal-only", action="store_true",
                        help="find a feasible nominal transition before varying the start")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--generations", type=int, default=88)
    parser.add_argument("--population", type=int, default=28)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--strength", type=float, default=.020)
    parser.add_argument("--grip", type=float, default=.07)
    parser.add_argument("--spread", type=float, default=.41)
    args = parser.parse_args()
    if args.seed is None:
        args.seed = 312_908 if args.mode == "train" else 950_231
    if (not all(np.isfinite(x) for x in (args.spread, args.strength, args.grip))
            or min(args.workers, args.generations, args.count) < 1 or args.population < 6
            or args.strength < 0 or not 0 <= args.grip < 1 or args.spread <= 0
            or not 2 <= args.batch <= 26):
        parser.error("invalid training or verification settings")
    tuning = load_tuning(args.tuning)
    if args.mode == "verify":
        _, bridge, feedback, launch = unpack(args.output)
        print(json.dumps(verify(args, tuning, bridge, feedback, launch), indent=2, allow_nan=False))
        return
    bridge = np.zeros(DIMENSIONS)
    feedback, launch = np.zeros(SHAPE), np.zeros((len(NAMES), FEATURE_COUNT))
    if args.initial:
        _, bridge, feedback, launch = unpack(args.initial)
    if args.feedback:
        _, feedback, launch = load_feedback(args.feedback)
    if args.launch:
        launch = decode(json.loads(args.launch.read_text(encoding="utf-8")))
    if args.retune_swing and len(bridge) == DIMENSIONS:
        bridge = np.pad(bridge, (0, EXPANDED - DIMENSIONS))
    train(args, tuning, bridge, feedback, launch)


if __name__ == "__main__":
    main()
