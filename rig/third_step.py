"""Search for a third step starting from the actual right-left landing."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
import os
from pathlib import Path
from types import SimpleNamespace
import time

import mujoco
import numpy as np

from balance_lab import Trial, starts
from benchmark_balance import get_policy
from landing_search import prefix_command
from probe import smoothstep
from recovery import Start, write_checkpoint
from walk_benchmark import read_actor
from walk_curriculum import load_tuning, score
from walk_handoff import HandoffCache, capture_point, unpack


FORMAT = "takeuma-third-step-v1"
SETTINGS = ("tempo", "roll_gain", "swing_gain", "fore", "lean", "knee", "elbow",
            "phase_lead_s", "early_pitch", "early_roll")
CENTER = np.array([.98, 1.17, 1.20, -.12, -.03, .095, .03, .42, -.12, 0])
SPAN = np.array([.34, .59, .64, .24, .23, .35, .35, .36, .26, .19])
LANDING_SETTINGS = (*SETTINGS, "plant_time", "tracking", "swing_tracking", "velocity_pitch",
                    "velocity_roll", "level_pitch", "level_roll", "support_hip", "support_elbow")
LANDING_CENTER = np.r_[CENTER, .98, .58, .37, .0, .0, .0, .0, .0, .0]
LANDING_SPAN = np.r_[SPAN, .42, .56, .36, .25, .25, .22, .24, .31, .32]
FREE_SETTINGS = (*LANDING_SETTINGS, "lift_hip", "lift_knee", "lift_elbow", "support_shift")
FREE_CENTER = np.r_[LANDING_CENTER, .05, -.14, .15, .08]
FREE_SPAN = np.r_[LANDING_SPAN, .37, .44, .46, .29]
WORKER = None


def construct(baseline, first, feedback_path, trial):
    return read_actor(feedback_path)[1](baseline, get_policy(first), trial)


def configure_bridge(chain, record):
    if "second_bridge" not in record:
        return
    bridge = np.asarray(record["second_bridge"], dtype=float)
    if not hasattr(chain, "bridge") or bridge.shape != chain.bridge.shape or not np.isfinite(bridge).all():
        raise ValueError("The coupled checkpoint needs its original handoff controller")
    chain.bridge = bridge


class SwingMotion:
    """Play an alternating swing about the motor posture inherited at landing."""

    def __init__(self, chain, tuning, swing=1):
        self.chain = chain
        self.tuning = tuning
        self.robot = chain.robot
        self.model, self.data = chain.model, chain.data
        self.dt = self.model.opt.timestep
        self.mode = mujoco.mjtState.mjSTATE_INTEGRATION
        self.swing, self.support = swing, 1 - swing
        self.state = None
        self.scratch = mujoco.MjData(self.model)
        self.probe = SimpleNamespace(data=self.scratch, rider=self.robot.rider)
        self.roll_mask = chain.roll_channels
        actuators = self.model.actuator_trnid[:, 0]
        self.dofs = self.model.jnt_dofadr[actuators]
        self.shoe_jac = np.zeros((3, self.model.nv))
        self.leg_axes = np.stack([self.robot.ids[name] for name in (
            "hip_pitch", "hip_roll", "knee", "ankle_pitch", "ankle_roll",
        )]).T
        self.peg_ids = tuple(self.robot.probe.pegs.values())
        self.shoe_ids = tuple(self.robot.probe.shoes.values())

    def prepare(self, observer=None):
        prior = self.chain.verify(self.tuning, observer=observer)
        if prior["passed"]:
            self.save_start()
        return prior

    def save_start(self):
        self.state = np.empty(mujoco.mj_stateSize(self.model, self.mode))
        mujoco.mj_getState(self.model, self.data, self.state, self.mode)

    def targets(self, base, elapsed, values):
        tempo, roll_gain, swing_gain, fore, lean, knee, elbow, lead, early_pitch, early_roll = values[:len(SETTINGS)]
        scratch = self.scratch
        scratch.xmat[self.robot.rider] = self.data.xmat[self.robot.rider]
        if self.swing == 0:
            scratch.xmat[self.robot.rider, [1, 3, 5, 7]] *= -1
        scratch.time = 0.0
        scratch.ctrl[:] = 0.0
        low, high = self.robot.low, self.robot.high
        prefix_command(self.probe, self.chain.profile, self.robot.ids, (low, high))
        reference = scratch.ctrl.copy()
        scratch.time = tempo * elapsed + lead * smoothstep(elapsed / .16)
        prefix_command(self.probe, self.chain.profile, self.robot.ids, (low, high))
        scratch.ctrl[:] -= reference
        correction = self.chain.reflection.motor_targets(scratch) if self.swing == 0 else scratch.ctrl
        correction[self.roll_mask] *= roll_gain
        correction[~self.roll_mask] *= swing_gain
        settle = smoothstep((scratch.time - 1.25) / .33)
        early = smoothstep(elapsed / .10) * (1 - smoothstep((elapsed - .52) / .50))
        ids = self.robot.ids
        pitch = settle * fore + early * early_pitch
        roll = (settle * lean + early * early_roll) * (1 if self.swing == 1 else -1)
        correction[ids["hip_pitch"]] += pitch
        correction[ids["ankle_pitch"]] -= pitch
        correction[ids["hip_roll"]] += roll
        correction[ids["ankle_roll"]] -= roll
        correction[ids["shoulder_pitch"]] += .48 * early * early_pitch
        correction[ids["wrist_pitch"]] -= .48 * early * early_pitch
        correction[ids["knee"][self.swing]] += settle * knee
        correction[ids["ankle_pitch"][self.swing]] -= settle * knee
        correction[ids["elbow"][self.swing]] += settle * elbow
        correction[ids["shoulder_pitch"][self.swing]] -= .50 * settle * elbow
        correction[ids["wrist_pitch"][self.swing]] -= .50 * settle * elbow
        if len(values) == len(FREE_SETTINGS):
            lift_hip, lift_knee, lift_elbow, shift = values[len(LANDING_SETTINGS):]
            swing_pulse = smoothstep((scratch.time - .63) / .33) * (1 - smoothstep((scratch.time - 1.24) / .40))
            lateral = early * shift * (1 if self.swing == 1 else -1)
            correction[ids["hip_roll"]] += lateral
            correction[ids["ankle_roll"]] -= lateral
            correction[ids["hip_pitch"][self.swing]] += swing_pulse * lift_hip
            correction[ids["knee"][self.swing]] += swing_pulse * lift_knee
            correction[ids["ankle_pitch"][self.swing]] -= swing_pulse * (lift_hip + lift_knee)
            correction[ids["elbow"][self.swing]] += swing_pulse * lift_elbow
            correction[ids["shoulder_pitch"][self.swing]] -= .5 * swing_pulse * lift_elbow
            correction[ids["wrist_pitch"][self.swing]] -= .5 * swing_pulse * lift_elbow
        self.data.ctrl[:] = np.clip(base + correction, low, high)

    def landing_control(self, elapsed, values):
        plant, tracking, swing_tracking, v_pitch, v_roll, level_pitch, level_roll, hip, elbow = values
        data, ids = self.data, self.robot.ids
        late = smoothstep((elapsed - plant + .28) / .35)
        medium = smoothstep((elapsed - .26) / .26)
        terminal = smoothstep((elapsed - plant + .12) / .42)
        if round(elapsed / self.dt) % max(1, round(.02 / self.dt)) == 0:
            capture, velocity = capture_point(self.chain)
            self.balance_offset = np.array([
                v_pitch * np.tanh((velocity[0] + 2 * capture[0]) / .25),
                v_roll * np.tanh((velocity[1] + 2 * capture[1]) / .22),
            ])
            for side, (shoe, peg, leg) in enumerate(zip(self.shoe_ids, self.peg_ids, self.leg_axes)):
                mujoco.mj_jacGeom(self.model, data, self.shoe_jac, None, shoe)
                jac = self.shoe_jac[:, self.dofs[leg]]
                peg_frame = data.geom_xmat[peg].reshape(3, 3)
                local = self.shoe_offset[side].copy()
                local[2] -= .004 * terminal
                error = data.geom_xpos[peg] + peg_frame @ local - data.geom_xpos[shoe]
                gain = tracking * medium if side == self.support else swing_tracking * medium + tracking * late
                correction = jac.T @ np.linalg.solve(jac @ jac.T + .008 * np.eye(3), error)
                self.foot_offset[side] = np.clip(gain * correction, -.42, .42)
        pitch, roll = terminal * self.balance_offset
        ctrl = data.ctrl
        ctrl[self.leg_axes] += self.foot_offset
        ctrl[ids["hip_pitch"]] += pitch + medium * hip
        ctrl[ids["ankle_pitch"]] += late * level_pitch - pitch - medium * hip
        ctrl[ids["hip_roll"]] += roll
        ctrl[ids["ankle_roll"]] += late * level_roll * (1 if self.swing == 1 else -1) - roll
        ctrl[ids["elbow"][self.support]] += late * elbow
        ctrl[ids["shoulder_pitch"][self.support]] -= .5 * late * elbow
        ctrl[ids["wrist_pitch"][self.support]] -= .5 * late * elbow
        np.clip(ctrl, self.robot.low, self.robot.high, out=ctrl)

    def walk(self, values, horizon, observer=None, pulse=None):
        data, robot = self.data, self.robot
        mujoco.mj_forward(self.model, data)
        beginning = float(data.time)
        base = data.ctrl.copy()
        tip_ids = [robot.tip_ids[self.support], robot.tip_ids[self.swing]]
        from_support, from_swing = data.geom_xpos[tip_ids].copy()
        support_side, swing_side = ("left", "right") if self.swing == 1 else ("right", "left")
        landing = len(values) >= len(LANDING_SETTINGS)
        if landing:
            self.shoe_offset = [data.geom_xmat[peg].reshape(3, 3).T @
                                (data.geom_xpos[shoe] - data.geom_xpos[peg])
                                for shoe, peg in zip(self.shoe_ids, self.peg_ids)]
            self.balance_offset = np.zeros(2)
            self.foot_offset = np.zeros_like(self.leg_axes, dtype=float)
        drift = lift = alone = longest = mounted = 0.0
        longest_mounted = final_peg_time = 0.0
        fell = False
        interval = round(.01 / self.dt)
        for tick in range(round(horizon / self.dt)):
            elapsed = tick * self.dt if landing else float(data.time) - beginning
            self.targets(base, elapsed, values)
            if landing:
                self.landing_control(elapsed, values[len(SETTINGS):len(LANDING_SETTINGS)])
            if pulse:
                start, axis, force = pulse
                data.xfrc_applied[robot.rider, axis] = force if start <= elapsed < start + .08 else 0.0
            mujoco.mj_step(self.model, data)
            if observer:
                observer(self.chain, "right_again" if self.swing == 1 else "left_again")
            support, swing = data.geom_xpos[tip_ids]
            drift = max(drift, float(np.linalg.norm(support[:2] - from_support[:2])))
            lift = max(lift, float(swing[2] - from_swing[2]))
            if (tick + 1) % interval:
                continue
            tips, pegs, grounded = robot.probe.contacts()
            fell = bool(grounded or data.xpos[robot.rider, 2] < .50 or data.xmat[robot.rider, 8] < .65)
            if fell:
                break
            singly_loaded = tips[support_side] > 30 and pegs[support_side] > 10 and tips[swing_side] < 1
            both_loaded = all(tips[side] > 10 and pegs[side] > 10 for side in ("left", "right"))
            alone = alone + interval * self.dt if singly_loaded else 0.0
            longest = max(longest, alone)
            mounted = mounted + interval * self.dt if both_loaded else 0.0
            if landing and elapsed > .64:
                longest_mounted = max(longest_mounted, mounted)
                final_peg_time += interval * self.dt * min(1., min(pegs.values()) / 60.)
        if pulse:
            data.xfrc_applied[robot.rider, pulse[1]] = 0.0
        advance = float(data.geom_xpos[tip_ids[1], 0] - from_swing[0])
        lifetime = float(data.time) - beginning
        physical = (not fell and lifetime >= horizon - self.dt and advance >= .10
                    and lift >= .015 and longest >= .10 and mounted >= .25)
        strict, relaxed = physical and drift <= .020, physical and drift <= .050
        clearance, velocity = capture_point(self.chain)
        capture_gap = float(np.linalg.norm(clearance))
        ready = bool(strict and capture_gap <= .045 and -.065 <= velocity[0] <= .21 and abs(velocity[1]) <= .14)
        value = (3.1 * lifetime + 4 * min(.45, mounted) + 2 * min(.35, longest)
                 + 5 * min(.20, max(0., advance)) - 12 * drift
                 - 7 * max(0., lift - .12) + 3 * strict)
        if landing:
            value += 2 * min(.65, longest_mounted) + 2 * final_peg_time
            value -= 5 * max(0., drift - .020)
        return {
            "start_s": round(beginning, 3), "duration_s": round(lifetime, 3), "fell": fell,
            "advance_m": round(advance, 4), "lift_m": round(lift, 4), "drift_m": round(drift, 4),
            "single_support_s": round(longest, 3), "final_mounted_s": round(mounted, 3),
            "longest_late_mounted_s": round(longest_mounted, 3),
            "capture_distance_m": round(capture_gap, 4),
            "com_velocity_m_s": velocity.round(4).tolist(), "handoff_ready": ready,
            "strict": bool(strict), "relaxed": bool(relaxed), "score": round(value, 6),
        }

    def evaluate(self, values, horizon, pulse=None):
        mujoco.mj_setState(self.model, self.data, self.state, self.mode)
        return self.walk(values, horizon, pulse=pulse)


def cases(args, seed, variations):
    """Use a common prefix to isolate recovery from a shove on the third swing."""
    if not getattr(args, "pulse_only", False):
        yield from ((trial, None) for trial in starts(seed, variations, args.strength, args.grip))
        return
    nominal = Trial(Start("nominal"))
    yield nominal, None
    rng = np.random.default_rng(seed)
    for _ in range(variations):
        yield nominal, (float(rng.choice([.30, .62, .95, 1.32])), int(rng.integers(2)),
                        float(rng.uniform(.5, 1.) * args.shove * rng.choice([-1, 1])))


def simulations(args, tuning, variations):
    after = read_checkpoint(args.after) if args.after else None
    prepared = {}
    for trial, pulse in cases(args, args.seed + 73917, variations):
        if trial not in prepared:
            chain = construct(args.baseline, args.first, args.feedback, trial)
            if after:
                configure_bridge(chain, after)
            motion = SwingMotion(chain, tuning)
            prior = motion.prepare()
            if after:
                earlier = motion.walk(swing_settings(after), after["horizon_s"]) if prior["passed"] else None
                motion = SwingMotion(chain, tuning, swing=0)
                if earlier and earlier["strict"]:
                    motion.save_start()
            prepared[trial] = motion
        yield prepared[trial], pulse


def init_worker(args, tuning):
    global WORKER
    search = settings_for(args)
    if args.couple_second:
        _, original, feedback, launch = unpack(args.feedback)
        cache = HandoffCache(args.baseline, args.first, tuning, feedback, launch)
        trials = tuple(starts(args.seed + 73917, args.variations, args.strength, args.grip))
        motions = [SwingMotion(chain, tuning) if (chain := cache.reset_at_launch(trial)) else None
                   for trial in trials]
        WORKER = motions, args.seconds, search, args.finish_balanced, False, (cache, trials, original)
        return
    probes = tuple(simulations(args, tuning, args.variations))
    if probes[0][0].state is None:
        raise ValueError("The nominal start does not complete the prerequisite steps")
    WORKER = probes, args.seconds, search, args.finish_balanced, bool(args.after), None


def trial_score(raw):
    probes, horizon, search, finish_balanced, later_step, coupled = WORKER
    center, span, _ = search
    values = center + span * np.tanh(raw[:len(center)])
    if coupled:
        cache, trials, original = coupled
        bridge = original + .68 * np.tanh(raw[len(center):])
        rows, scores = [], []
        for probe, trial in zip(probes, trials):
            chain = cache.reset_at_launch(trial) if probe else None
            prior = None
            if chain is not None:
                chain.bridge = bridge
                prior = chain.continue_step(*cache.targets)
            row = probe.walk(values, horizon) if prior and prior["passed"] else None
            rows.append(row)
            scores.append(.4 * score(prior) + (row["score"] if row else 0.0))
    else:
        rows = [probe.evaluate(values, horizon, pulse) if probe.state is not None else None
                for probe, pulse in probes]
        scores = [row["score"] if row else 0.0 for row in rows]
    if finish_balanced:
        for i, row in enumerate(rows):
            if row:
                vx, vy = row["com_velocity_m_s"]
                scores[i] += (9 * row["handoff_ready"] - 7 * min(.70, row["capture_distance_m"])
                              - 3 * min(.65, max(0., -vx)) - 2 * min(.60, abs(vy)))
    if later_step:
        for i, row in enumerate(rows):
            if row:
                scores[i] += (26 * min(.13, max(0., row["advance_m"])) + 24 * min(.08, row["lift_m"])
                              + 8 * min(.20, row["single_support_s"]) - 6 * (row["lift_m"] < .015))
    return (sum(row is not None and row["strict"] for row in rows),
            sum(row is not None and row["relaxed"] for row in rows),
            .65 * float(np.mean(scores)) + .35 * min(scores), rows[0])


def settings_for(args):
    if args.free_swing:
        return FREE_CENTER, FREE_SPAN, FREE_SETTINGS
    if args.track_landing:
        return LANDING_CENTER, LANDING_SPAN, LANDING_SETTINGS
    return CENTER, SPAN, SETTINGS


def fit(args, tuning):
    rng = np.random.default_rng(args.seed)
    defaults, span, names = settings_for(args)
    center = np.zeros(len(defaults))
    if args.initial:
        record = json.loads(args.initial.read_text(encoding="utf-8"))
        initial = np.array([record["settings"].get(name, default) for name, default in zip(names, defaults)])
        center = np.arctanh(np.clip((initial - defaults) / span, -.999, .999))
    if args.couple_second:
        _, original, _, _ = unpack(args.feedback)
        center = np.r_[center, np.zeros_like(original)]
    spread = np.full_like(center, args.spread)
    incumbent = center.copy()
    best = (-1, -1, -np.inf)
    tick = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker,
                             initargs=(args, tuning)) as pool:
        for generation in range(1, args.generations + 1):
            probes = np.clip(rng.normal(center, spread, (args.population - 2, len(center))), -4, 4)
            batch = [incumbent, center, *probes]
            outcomes = list(pool.map(trial_score, batch))
            order = sorted(range(len(outcomes)), key=lambda i: outcomes[i][:3], reverse=True)
            highest = outcomes[order[0]]
            if highest[:3] > best:
                incumbent, best = batch[order[0]].copy(), highest[:3]
                values = defaults + span * np.tanh(incumbent[:len(defaults)])
                write_checkpoint(args.output, {
                    "format": FORMAT, "generation": generation, "seed": args.seed,
                    "horizon_s": args.seconds, "settings": dict(zip(names, values.tolist())),
                    "training_strict": best[0], "training_relaxed": best[1],
                    "training_total": args.variations + 1, "nominal": highest[3],
                    "first": args.first.name, "tuning": args.tuning.name,
                    "feedback": args.feedback.name if args.feedback else None,
                    **({"after": args.after.name} if args.after else {}),
                    **({"second_bridge": (original + .68 * np.tanh(incumbent[len(defaults):])).tolist()}
                       if args.couple_second else {}),
                })
            elite = np.stack([batch[i] for i in order[:max(4, args.population // 6)]])
            center = .20 * center + .80 * elite.mean(axis=0)
            spread = np.maximum(.033, .72 * spread + .28 * elite.std(axis=0))
            if generation == 1 or generation % 5 == 0 or generation == args.generations:
                stage = "Fourth" if args.after else "Third"
                print(f"{stage} {generation}/{args.generations} | strict {best[0]} relaxed {best[1]} | "
                      f"{best[2]:.3f} | {time.perf_counter() - tick:.1f} s", flush=True)


def read_checkpoint(path):
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("format") != FORMAT:
        raise ValueError(f"Invalid swing checkpoint: {path.name}")
    return record


def swing_settings(record):
    if "lift_hip" in record["settings"]:
        names = FREE_SETTINGS
    else:
        names = LANDING_SETTINGS if "tracking" in record["settings"] else SETTINGS
    return [record["settings"][name] for name in names]


def verify(args, tuning, observer=None):
    record = read_checkpoint(args.output)
    after_path = getattr(args, "after", None)
    if after_path is None and record.get("after"):
        after_path = args.output.with_name(record["after"])
    after = read_checkpoint(after_path) if after_path else None
    feedback = args.feedback
    if feedback is None and record.get("feedback"):
        feedback = args.output.with_name(record["feedback"])
    values = swing_settings(record)
    rows = []
    for trial, pulse in cases(args, args.seed, args.variations):
        chain = construct(args.baseline, args.first, feedback, trial)
        configure_bridge(chain, after or record)
        probe = SwingMotion(chain, tuning)
        previous = probe.prepare(observer=observer)
        case = {"start": trial.case.__dict__, "grip_scale": trial.friction_scale, "first_two": previous}
        if after:
            third = probe.walk(swing_settings(after), after["horizon_s"], observer) if previous["passed"] else None
            probe = SwingMotion(chain, tuning, swing=0)
            case["fourth_pulse"] = pulse
            case["fourth"] = probe.walk(values, record["horizon_s"], observer, pulse) if third and third["strict"] else None
        else:
            third = probe.walk(values, record["horizon_s"], observer, pulse) if previous["passed"] else None
            case["third_pulse"] = pulse
        case["third"] = third
        rows.append(case)
    summary = {
        "seed": args.seed, "strength_m_s": args.strength, "cases": rows, "total": len(rows),
        "two_step_passes": sum(row["first_two"]["passed"] for row in rows),
        "third_strict": sum(row["third"] is not None and row["third"]["strict"] for row in rows),
        "third_relaxed": sum(row["third"] is not None and row["third"]["relaxed"] for row in rows),
    }
    if after:
        summary.update({f"fourth_{gate}": sum(row["fourth"] is not None and row["fourth"][gate] for row in rows)
                        for gate in ("strict", "relaxed")})
    return summary


def grid(args, tuning):
    motion, _ = next(simulations(args, tuning, 0))
    if motion.state is None:
        return {"cases": 0, "ranked": []}
    rows = []
    for tempo, roll, swing, lead, pitch in itertools.product(
            (.84, 1.03), (.87, 1.40), (.98, 1.38), (.33, .62), (-.21, -.05)):
        values = CENTER.copy()
        values[[0, 1, 2, 7, 8]] = [tempo, roll, swing, lead, pitch]
        row = motion.evaluate(values, args.seconds)
        rows.append({"settings": dict(zip(SETTINGS, values.tolist())), **row})
    ranked = sorted(rows, key=lambda case: (case["strict"], case["relaxed"], case["score"]), reverse=True)
    return {"cases": len(rows), "ranked": ranked}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "verify", "grid"))
    rig = Path(__file__).resolve().parent
    parser.add_argument("--first", type=Path, default=rig / "plant-profile.json")
    parser.add_argument("--baseline", type=Path, default=rig / "step-policy.json")
    parser.add_argument("--tuning", type=Path, default=rig / "chained-tune.json")
    parser.add_argument("--output", type=Path, default=rig / "third-experiment.json")
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--after", type=Path, help="start a mirrored fourth swing after a verified third step")
    parser.add_argument("--feedback", "--second", dest="feedback", type=Path,
                        help="use a learned second-swing feedback or handoff checkpoint")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--generations", type=int, default=60)
    parser.add_argument("--population", type=int, default=26)
    parser.add_argument("--variations", type=int, default=0)
    parser.add_argument("--seed", type=int, default=786_102)
    parser.add_argument("--strength", type=float, default=.010)
    parser.add_argument("--grip", type=float, default=.035)
    parser.add_argument("--spread", type=float, default=.52)
    parser.add_argument("--seconds", type=float, default=2.25)
    parser.add_argument("--track-landing", action="store_true", help="learn shoe-to-peg alignment feedback")
    parser.add_argument("--free-swing", action="store_true", help="learn independent joint targets for swing clearance")
    parser.add_argument("--finish-balanced", action="store_true", help="optimize the landing momentum for another step")
    parser.add_argument("--couple-second", action="store_true", help="also retune the preceding handoff")
    parser.add_argument("--pulse-only", action="store_true", help="apply perturbations only on the third swing")
    parser.add_argument("--shove", type=float, default=3., help="maximum 80 ms third-swing shove in newtons")
    args = parser.parse_args()
    if args.couple_second and (not (args.track_landing or args.free_swing) or not args.feedback):
        parser.error("--couple-second requires --track-landing and a second-step handoff checkpoint")
    if args.couple_second and (args.pulse_only or args.after):
        parser.error("use separate runs to retune the handoff and evaluate a later swing")
    if args.after and args.feedback is None:
        after = read_checkpoint(args.after)
        if after.get("after"):
            parser.error("--after must point to a third-step checkpoint")
        parent = after.get("feedback")
        args.feedback = args.after.with_name(parent) if parent else None
    if (not all(np.isfinite(v) for v in (args.strength, args.grip, args.spread, args.seconds, args.shove))
            or args.strength < 0 or not 0 <= args.grip < 1 or args.spread <= 0
            or args.seconds < 1.5 or min(args.workers, args.generations) < 1
            or args.population < 6 or args.variations < 0 or args.shove <= 0):
        parser.error("invalid search or evaluation settings")
    tuning = load_tuning(args.tuning)
    if args.mode == "train":
        fit(args, tuning)
    else:
        result = verify(args, tuning) if args.mode == "verify" else grid(args, tuning)
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
