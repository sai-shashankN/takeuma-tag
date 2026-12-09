"""Train stationary balance from scratch on the rebuilt Takeuma rig."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import count
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from continuous_train import exclusive, read, write
import grip


MODEL = Path(__file__).with_name("takeuma_standing.xml")
DIRECTORY = MODEL.parent / "walking" / "standing-reset"
SIDES = ("left", "right")
STAGES = (3., 6., 10.)
# v3.2 model: 250 mm footrest blocks (ball and arch on them), toes 20 mm behind the shaft surface, CoM over the rubber caps (solved by
# walking/noclip-v3/solve_mount_pose.py). v2 was [.056, .10, -.19, .09, -.056, 0., .05, 2.15].
POSE = np.array([.056, -.0774, -.19, .2674, -.056, 0., .05, 2.15])  # v3.3 toe brace (v3.2: hip -.1049, ankle .2949)
MOUNT_TILT = .1595  # v3.3 (toe braced against the pole; v3.2 was .1619): pole tilt at the mount (noclip-v3/solve_mount_pose.py); footrest blocks are level at this tilt (v2: .132)
MIRROR = np.array([-1., 1., 1., 1., -1., -1., 1., 1.])
BIAS = np.array([.075, .20, .17, .24, .14, .10, .21, .24])
SHAPE = (4, len(POSE))
WORKER = None


def cap_support(m, tilt, side="left"):
    """Lowest point of the pole's tip geom, relative to the pole origin (the grip), for a pole pitched `tilt` (top
    forward). Works for the v3 ellipsoid rubber cap and the v2 sphere alike."""
    g = m.geom(f"{side}_tip")
    rotation = np.array([[math.cos(tilt), 0., math.sin(tilt)], [0., 1., 0.], [-math.sin(tilt), 0., math.cos(tilt)]])
    shape = rotation @ np.diag(g.size if m.geom_type[g.id] == mujoco.mjtGeom.mjGEOM_ELLIPSOID else [g.size[0]] * 3)
    down = np.array([0., 0., -1.])
    direction = shape @ shape.T @ down
    return rotation @ g.pos + direction / math.sqrt(down @ direction)


def cap_depth(m, tilt):
    """Height of the grip above the floor when the cap's lowest point touches it."""
    return -cap_support(m, tilt)[2]


class Standing:
    def __init__(self):
        self.model = grip.load_model(MODEL)  # callback-safe compile (grip.py)
        self.data = mujoco.MjData(self.model)
        self.body = self.model.body("rider").id
        self.floor = self.model.geom("floor").id
        self.tips = [self.model.geom(f"{side}_tip").id for side in SIDES]
        self.pads = [self.model.geom(f"{side}_peg").id for side in SIDES]
        self.shoes = [self.model.geom(f"{side}_shoe").id for side in SIDES]
        self.palms = [self.model.site(f"{side}_palm").id for side in SIDES]
        self.poles = [self.model.joint(f"{side}_pole_base").qposadr[0] for side in SIDES]
        self.joints = self.model.jnt_qposadr[self.model.actuator_trnid[:, 0]]
        self.weight = float(self.model.body_subtreemass[self.body] * abs(self.model.opt.gravity[2]))
        self.wrench = np.zeros(6)
        self.initial = self.mount()
        grip.attach(self)  # twist-resisting grip, when configured (grip.py)

    def mount(self):
        m, d = self.model, self.data
        d.qpos[self.joints] = np.r_[POSE, MIRROR * POSE]
        mujoco.mj_forward(m, d)
        tilt = MOUNT_TILT
        offset = np.mean(d.site_xpos[self.palms, 2]) - d.qpos[2]
        d.qpos[2] = cap_depth(m, tilt) - offset
        mujoco.mj_forward(m, d)
        for address, palm in zip(self.poles, self.palms):
            d.qpos[address:address + 3] = d.site_xpos[palm]
            d.qpos[address + 3:address + 7] = [math.cos(tilt / 2), 0., math.sin(tilt / 2), 0.]
        return d.qpos.copy()

    def loads(self):
        feet, tips, grounded = [0., 0.], [0., 0.], False
        for index, contact in enumerate(self.data.contact):
            a, b = contact.geom1, contact.geom2
            mujoco.mj_contactForce(self.model, self.data, index, self.wrench)
            if self.wrench[0] < 1.:
                continue
            vertical = float(self.wrench[:3] @ contact.frame.reshape(3, 3)[:, 2])
            if a == self.floor or b == self.floor:
                other = b if a == self.floor else a
                if other in self.tips:
                    tips[self.tips.index(other)] += abs(vertical)
                else:
                    grounded = True
            for i, (shoe, pad) in enumerate(zip(self.shoes, self.pads)):
                if a == pad and b == shoe:
                    feet[i] += vertical
                elif a == shoe and b == pad:
                    feet[i] -= vertical
        return feet, tips, grounded

    def targets(self, policy):
        d, m = self.data, self.model
        mujoco.mj_subtreeVel(m, d)
        com = d.subtree_com[self.body]
        velocity = d.subtree_linvel[self.body, :2]
        support = d.geom_xpos[self.tips, :2].mean(axis=0)
        capture = com[:2] - support + .29 * velocity
        up = d.xmat[self.body].reshape(3, 3)[:, 2]
        pitch = np.tanh(capture[0] / .075)
        lateral = np.tanh(capture[1] / .070)
        lean = np.tanh(up[0] / .17)
        shared = POSE + BIAS * np.tanh(policy[0] + pitch * policy[1] + lean * policy[2])
        shift = BIAS * np.tanh(lateral * policy[3])
        d.ctrl[:] = np.clip(np.r_[shared + shift, MIRROR * (shared - shift)], *m.actuator_ctrlrange.T)

    def run(self, policy, seconds, perturb=(0., 0.), observer=None):
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        d.qpos[:] = self.initial
        d.qvel[:2] = perturb
        mujoco.mj_forward(m, d)
        start = d.geom_xpos[self.tips, :2].copy()
        rms, peak, drift, steady, trace = 0., 0., 0., 0., []
        for tick in range(round(seconds / m.opt.timestep)):
            if tick % 6 == 0:
                self.targets(policy)
            mujoco.mj_step(m, d)
            if tick % 6:
                continue
            feet, tips, grounded = self.loads()
            fraction = sum(feet) / self.weight
            lean = math.degrees(math.acos(np.clip(d.xmat[self.body, 8], -1., 1.)))
            drift = max(drift, float(np.linalg.norm(d.geom_xpos[self.tips, :2] - start, axis=1).max()))
            rms += lean * lean
            peak = max(peak, lean)
            trace.append((float(d.time), fraction, *feet, *tips))
            if observer:
                observer(self, trace[-1])
            fell = grounded or lean > 38. or d.qpos[2] < self.initial[2] - .26 or not np.isfinite(d.qpos).all()
            if fell:
                break
            both = min(feet) >= .16 * self.weight and min(tips) >= .12 * self.weight and fraction >= .75
            steady = steady + 6 * m.opt.timestep if both else 0.
        recent = [sample for sample in trace if sample[0] >= d.time - 1.]
        average = np.mean(recent, axis=0)
        tilt = math.sqrt(rms / len(trace))
        passed = (not fell and d.time >= seconds - .003 and steady >= .75 and drift <= .055
                  and tilt <= 9. and .80 <= average[1] <= 1.15)
        return {"seconds": round(float(d.time), 3), "passed": bool(passed), "fell": bool(fell),
                "feet_weight_fraction": round(float(average[1]), 3), "feet_n": average[2:4].round(1).tolist(),
                "tips_n": average[4:6].round(1).tolist(), "loaded_seconds": round(steady, 3),
                "torso_rms_deg": round(tilt, 2), "torso_peak_deg": round(peak, 2), "tip_drift_m": round(drift, 4)}


def initialize():
    global WORKER
    WORKER = Standing()


# Training pushes cover both fore-aft and lateral starts, about 25% stronger than the
# validation cases so the held-out check stays different and slightly easier.
TRAIN_PUSHES = ((.02, 0.), (-.02, 0.), (0., .017), (0., -.017))
SCORING = 2


def evaluate(job):
    policy, seconds = job
    row = WORKER.run(policy, seconds)
    rows = [row]
    if row["passed"]:
        rows.extend(WORKER.run(policy, seconds, velocity) for velocity in TRAIN_PUSHES)
    scores = [4 * r["seconds"] + 3 * min(2., r["loaded_seconds"]) - .25 * r["torso_rms_deg"]
              - 32 * r["tip_drift_m"] - 5 * abs(1 - r["feet_weight_fraction"]) - 8 * r["fell"] for r in rows]
    return (sum(r["passed"] for r in rows), float(.5 * min(scores) + .5 * np.mean(scores))), row


HELD_OUT = ((0., 0.), (.016, 0.), (-.016, 0.), (0., .014), (0., -.014))


def validate(policy, seconds, arena=None, cases=HELD_OUT):
    arena = arena or Standing()
    results = [{"start_velocity_m_s": case, **arena.run(policy, seconds, case)} for case in cases]
    return {"duration_s": seconds, "passed": sum(r["passed"] for r in results), "total": len(results), "cases": results}


def train(args):
    folder = args.directory.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    path, stop = folder / "state.json", folder / "stop.request"
    rng = np.random.default_rng(args.seed)
    with exclusive(folder / "trainer.lock"), (folder / "training.log").open("a", encoding="utf-8") as log:
        if path.is_file():
            state = read(path)
            rng.bit_generator.state = state["rng"]
            if state.get("scoring") != SCORING:
                # Ranks from the old case set are not comparable; the incumbent is re-scored next generation.
                state.update(scoring=SCORING, rank=[-1, -1e9])
        else:
            zero = np.zeros(SHAPE).tolist()
            state = {"generation": 0, "stage": 0, "center": zero, "incumbent": zero,
                     "spread": np.full(SHAPE, .55).tolist(), "rank": [-1, -1e9], "verified_seconds": 0,
                     "scoring": SCORING}
        stop.unlink(missing_ok=True)
        with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize) as pool:
            for _ in range(args.generations) if args.generations else count():
                if stop.exists():
                    print("Training stopped at the last saved generation.", file=log, flush=True)
                    break
                if state["stage"] >= len(STAGES):
                    break
                gen = state["generation"] + 1
                seconds = STAGES[state["stage"]]
                center, incumbent, spread = (np.asarray(state[key]) for key in ("center", "incumbent", "spread"))
                if gen % 26 == 0:
                    spread = np.maximum(spread, .38)
                    center = incumbent
                samples = rng.normal(center, spread, (args.population - 2, *SHAPE))
                # Keep the learned mount while searching the fore-aft feedback separately.
                samples[::3] = incumbent + rng.normal(0., .23, samples[::3].shape)
                samples[::3, 0] = incumbent[0]
                samples[::3, 3] = incumbent[3]
                samples[1::3] = incumbent + rng.normal(0., .048, samples[1::3].shape)
                candidates = np.asarray([incumbent, center, *np.clip(samples, -3.0, 3.0)])
                ratings = list(pool.map(evaluate, ((candidate, seconds) for candidate in candidates)))
                order = sorted(range(len(ratings)), key=lambda i: ratings[i][0], reverse=True)
                rank, result = ratings[order[0]]
                improved = rank > tuple(state["rank"])
                if improved:
                    incumbent = candidates[order[0]].copy()
                    state.update(incumbent=incumbent.tolist(), rank=list(rank), metrics=result)
                elite = candidates[order[:max(3, args.population // 5)]]
                state.update(generation=gen, rng=rng.bit_generator.state,
                             center=(.24 * center + .76 * elite.mean(axis=0)).tolist(),
                             spread=np.maximum(.04, .72 * spread + .28 * elite.std(axis=0)).tolist())
                row = state["metrics"]
                checkpoint = {"generation": gen, "duration_s": seconds, "weights": incumbent.tolist(), "nominal": row}
                if gen == 1 or gen % args.archive_every == 0:
                    write(folder / f"standing-g{gen:06d}.json", checkpoint)
                # Validate every new incumbent that holds the nominal start; the held-out
                # pushes are milder than the training pushes, so they can pass first.
                if improved and rank[0] >= 1:
                    report = validate(incumbent, seconds)
                    print(f"Held-out check: {report['passed']}/{report['total']} at {seconds:g} s.", file=log, flush=True)
                    if report["passed"] == report["total"]:
                        write(folder / f"standing-{int(seconds)}s-verified.json", checkpoint)
                        write(folder / f"standing-{int(seconds)}s-holdout.json", report)
                        state.update(stage=state["stage"] + 1, verified_seconds=seconds, rank=[-1, -1e9])
                        print(f"Verified {seconds:g} s in all {report['total']} trials.", file=log, flush=True)
                write(path, state)
                print(f"Generation {gen}: {row['seconds']:.3f}/{seconds:g} s, "
                      f"feet {row['feet_weight_fraction']:.1%} of body weight, RMS tilt {row['torso_rms_deg']:.1f}°",
                      file=log, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("probe", "train", "verify"))
    parser.add_argument("--directory", type=Path, default=DIRECTORY)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--seconds", type=float, default=3.)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--population", type=int, default=18)
    parser.add_argument("--generations", type=int, default=0)
    parser.add_argument("--archive-every", type=int, default=8)
    parser.add_argument("--seed", type=int, default=959177)
    args = parser.parse_args()
    if (not math.isfinite(args.seconds) or args.seconds < .02 or args.generations < 0
            or args.population < 6 or min(args.workers, args.archive_every) < 1):
        parser.error("Invalid duration or training size")
    if args.mode == "train":
        train(args)
    elif args.mode == "verify":
        if not args.checkpoint:
            parser.error("verify requires --checkpoint")
        checkpoint = read(args.checkpoint)
        print(json.dumps(validate(np.asarray(checkpoint["weights"]), checkpoint["duration_s"]), indent=2))
    else:
        rig = Standing()
        result = rig.run(np.zeros(SHAPE), args.seconds)
        print(json.dumps({"rider_mass_kg": rig.weight / 9.81, **result}, indent=2))


if __name__ == "__main__":
    main()
