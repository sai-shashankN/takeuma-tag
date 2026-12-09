"""Train a feedback hold between stilt swings using the live landing state."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import mujoco
import numpy as np

from balance_lab import Trial
from landing_planner import restore, snapshot
from probe import smoothstep
from recovery import Start, write_checkpoint
from sequence_lab import lineage, options, play
from walk_curriculum import load_tuning
from walk_handoff import capture_point


FORMAT = "takeuma-standing-handoff-v1"
GAIN_SHAPE = (8, 4)
ACTION_LIMITS = np.array([.26, .22, .21, .26, .26, .20, .19, .19])
WORKER = None


def hold(chain, weights, seconds, pulse=None, observer=None, transfer=None, ramp=0., drift_weight=50.):
    model, data, robot = chain.model, chain.data, chain.robot
    mujoco.mj_forward(model, data)
    origin = data.geom_xpos[robot.tip_ids, :2].copy()
    ids, base = robot.ids, data.ctrl.copy()
    dt = model.opt.timestep
    count = max(1, round(.02 / dt))
    final = total = drift = elapsed = 0.
    fell = False
    initial, _ = capture_point(chain)
    if transfer is not None:
        old_com = data.subtree_com[robot.rider].copy()
        _, old_velocity = capture_point(chain)
        initial_projection = old_com[:2] + old_velocity * np.sqrt(max(.4, old_com[2]) / 9.81)
        support, fraction = transfer
        shift = fraction * (origin[support] - initial_projection)
    for tick in range(round(seconds / dt)):
        elapsed = tick * dt
        if tick % count == 0:
            error, world_velocity = capture_point(chain)
            error -= initial
            if transfer is not None:
                com = data.subtree_com[robot.rider]
                projected = com[:2] + world_velocity * np.sqrt(max(.4, com[2]) / 9.81)
                desired = initial_projection + shift * smoothstep(elapsed / (.76 * seconds))
                error = projected - desired
            rot = data.xmat[robot.rider].reshape(3, 3)
            yaw = np.arctan2(rot[1, 0], rot[0, 0])
            body_heading = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
            ex, ey = body_heading @ error
            vx, vy = body_heading @ world_velocity
            features = np.clip([
                (1., ex / .07, vx / .23, data.qvel[4] / .90),
                (1., ey / .07, vy / .23, data.qvel[3] / .90),
            ], -3., 3.)
            first = weights[:4] @ features[0]
            second = weights[4:] @ features[1]
            action = ACTION_LIMITS * np.tanh(np.r_[first, second])
            if ramp:
                action *= smoothstep(elapsed / ramp)
            pitch, ankle, reach, wrist, roll, sole, shoulder, lateral = action
            ctrl = data.ctrl
            ctrl[:] = base
            ctrl[ids["hip_pitch"]] += pitch
            ctrl[ids["ankle_pitch"]] += ankle - pitch
            ctrl[ids["shoulder_pitch"]] += reach
            ctrl[ids["wrist_pitch"]] += wrist - reach
            ctrl[ids["hip_roll"]] += roll
            ctrl[ids["ankle_roll"]] += sole - roll
            ctrl[ids["shoulder_roll"]] += shoulder
            ctrl[ids["wrist_roll"]] += lateral - shoulder
            np.clip(ctrl, robot.low, robot.high, out=ctrl)
        if pulse is not None:
            when, axis, force = pulse
            data.xfrc_applied[robot.rider, axis] = force if when <= elapsed < when + .08 else 0.
        mujoco.mj_step(model, data)
        if observer:
            observer(chain)
        if (tick + 1) % count:
            continue
        tips, pegs, ground = robot.probe.contacts()
        fell = bool(ground or data.xpos[robot.rider, 2] < .50 or data.xmat[robot.rider, 8] < .65)
        if fell:
            break
        drift = max(drift, float(np.linalg.norm(data.geom_xpos[robot.tip_ids, :2] - origin, axis=1).max()))
        loaded = min(tips.values()) > 10 and min(pegs.values()) > 10
        final = final + dt * count if loaded else 0.
        total += dt * count if loaded else 0.
    if pulse is not None:
        data.xfrc_applied[robot.rider, pulse[1]] = 0.
    elapsed += dt
    gap, velocity = capture_point(chain)
    speed = float(np.linalg.norm(velocity))
    passed = bool(not fell and elapsed >= seconds - dt / 2 and final >= .25 and drift <= .02)
    score = 2.3 * elapsed + total + 2 * min(.65, final) - drift_weight * drift - min(2., 4 * speed)
    result = {"duration_s": round(elapsed, 3), "passed": passed, "fell": fell,
            "max_tip_drift_m": round(drift, 4), "loaded_s": round(total, 3), "final_loaded_s": round(final, 3),
            "capture_gap_m": round(float(np.linalg.norm(gap)), 4), "final_speed_m_s": round(speed, 4)}
    if transfer is not None:
        com = data.subtree_com[robot.rider]
        projected = com[:2] + velocity * np.sqrt(max(.4, com[2]) / 9.81)
        remaining = float(np.linalg.norm(projected - initial_projection - shift))
        tips, _, _ = robot.probe.contacts()
        side = ("left", "right")[support]
        share = tips[side] / max(1., sum(tips.values()))
        score -= 22 * remaining
        score += 1.4 * share
        result.update({"support_side": side, "support_load_share": round(share, 4),
                       "capture_target_gap_m": round(remaining, 4)})
    return {**result, "score": round(score, 6)}


def pulses(seed, count, strength):
    yield None
    if not strength:
        return
    rng = np.random.default_rng(seed)
    for _ in range(count):
        yield (float(rng.choice([.30, .64, .93, 1.35])), int(rng.integers(2)),
               float(rng.uniform(.5, 1.) * strength * rng.choice([-1., 1.])))


def prepare(args):
    tuning = load_tuning(args.tuning)
    trial = Trial(Start("nominal"))
    states = []
    for prefix in args.prefix:
        route = lineage(prefix)
        row, chain = play(args, tuning, route, trial)
        if not row["passed"]:
            raise ValueError(f"Prefix failed: {prefix.name}")
        states.append((chain, snapshot(chain)))
    return states


def worker(args):
    global WORKER
    WORKER = (prepare(args), args.seconds, tuple(pulses(args.seed + 42_083, args.variations, args.shove)),
              args.transfer, args.ramp, args.drift_weight)


def rate(raw):
    states, duration, fixtures, transfer, ramp, drift_weight = WORKER
    weights = raw.reshape(GAIN_SHAPE)
    rows = []
    for chain, state in states:
        for pulse in fixtures:
            restore(chain, state)
            rows.append(hold(chain, weights, duration, pulse, transfer=transfer, ramp=ramp, drift_weight=drift_weight))
    scores = [row["score"] for row in rows]
    return sum(row["passed"] for row in rows), float(.75 * np.mean(scores) + .25 * min(scores)), rows


def train(args):
    rng = np.random.default_rng(args.seed)
    center = np.zeros(np.prod(GAIN_SHAPE))
    if args.initial:
        center[:] = unpack(args.initial).ravel()
    best, incumbent = (-1, -np.inf), center.copy()
    spread = np.full_like(center, args.spread)
    latest = None
    with ProcessPoolExecutor(max_workers=args.workers, initializer=worker, initargs=(args,)) as pool:
        for generation in range(1, args.generations + 1):
            batch = [incumbent, center, *np.clip(rng.normal(center, spread,
                     (args.population - 2, len(center))), -4., 4.)]
            scores = list(pool.map(rate, batch))
            order = sorted(range(len(scores)), key=lambda index: scores[index][:2], reverse=True)
            rating = scores[order[0]]
            if rating[:2] > best:
                incumbent, best = batch[order[0]].copy(), rating[:2]
                latest = {
                    "format": FORMAT, "generation": generation, "seed": args.seed,
                    "weights": incumbent.reshape(GAIN_SHAPE).tolist(), "seconds": args.seconds,
                    "training_passes": best[0], "training_total": len(rating[2]), "training_rows": rating[2],
                    **({"transfer": args.transfer} if args.transfer else {}),
                    **({"ramp_s": args.ramp} if args.ramp else {}),
                }
                write_checkpoint(args.output, latest)
            if args.archive_every and (generation in (1, args.generations) or generation % args.archive_every == 0):
                path = args.output.with_name(f"{args.output.stem}-seed-{args.seed}-g{generation:04d}{args.output.suffix}")
                archived = {**latest, "archived_at_generation": generation}
                if path.exists():
                    if json.loads(path.read_text(encoding="utf-8")) != archived:
                        raise FileExistsError(f"An earlier training snapshot already exists: {path}")
                else:
                    write_checkpoint(path, archived)
            elite = np.stack([batch[i] for i in order[:max(4, args.population // 6)]])
            center = .20 * center + .80 * elite.mean(axis=0)
            spread = np.maximum(.04, .72 * spread + .28 * elite.std(axis=0))
            if generation == 1 or generation % 10 == 0 or generation == args.generations:
                print(f"Hold {generation}/{args.generations}: {best[0]}/{len(rating[2])} "
                      f"passes, score {best[1]:.3f}", flush=True)


def read_controller(path):
    record = json.loads(path.read_text(encoding="utf-8"))
    weight = np.asarray(record["weights"], dtype=float)
    if record["format"] != FORMAT or weight.shape != GAIN_SHAPE or not np.isfinite(weight).all():
        raise ValueError("Invalid standing handoff checkpoint")
    transfer = record.get("transfer")
    if transfer is not None and (len(transfer) != 2 or transfer[0] not in (0, 1)
                                 or not 0 <= transfer[1] <= 1):
        raise ValueError("Invalid standing weight transfer")
    ramp = record.get("ramp_s", 0.)
    if not np.isfinite(ramp) or ramp < 0:
        raise ValueError("Invalid standing feedback ramp")
    return weight, transfer, ramp


def unpack(path):
    return read_controller(path)[0]


def verify(args):
    rows = []
    gain, transfer, ramp = read_controller(args.initial) if args.initial else (np.zeros(GAIN_SHAPE), None, 0.)
    if args.transfer:
        transfer = args.transfer
    for prefix, (chain, state) in zip(args.prefix, prepare(args)):
        for pulse in pulses(args.seed, args.variations, args.shove):
            restore(chain, state)
            rows.append({"prefix": prefix.name, "pulse": pulse,
                         **hold(chain, gain, args.seconds, pulse, transfer=transfer, ramp=ramp)})
    write_checkpoint(args.output, {"seed": args.seed, "passes": sum(row["passed"] for row in rows),
                                   "total": len(rows), "cases": rows})
    print(f"Hold passed {sum(row['passed'] for row in rows)}/{len(rows)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "verify"))
    options(parser, fixtures=False)
    parser.add_argument("--variations", type=int, default=0)
    parser.add_argument("--prefix", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--seconds", type=float, default=3.)
    parser.add_argument("--shove", type=float, default=0.)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--generations", type=int, default=80)
    parser.add_argument("--archive-every", type=int, default=0)
    parser.add_argument("--population", type=int, default=28)
    parser.add_argument("--spread", type=float, default=.65)
    parser.add_argument("--ramp", type=float, default=0., help="seconds over which to blend the new motor targets")
    parser.add_argument("--drift-weight", type=float, default=50.)
    parser.add_argument("--transfer-to", choices=("left", "right"))
    parser.add_argument("--transfer-fraction", type=float, default=.38)
    args = parser.parse_args()
    if (min(args.workers, args.generations) < 1 or args.population < 6 or args.variations < 0
            or args.seconds < .5 or args.shove < 0 or args.spread <= 0 or args.archive_every < 0
            or not 0 <= args.transfer_fraction <= 1
            or args.ramp < 0 or args.drift_weight <= 0
            or not np.isfinite([args.seconds, args.shove, args.spread, args.ramp, args.drift_weight]).all()):
        parser.error("invalid hold or training configuration")
    args.transfer = None if args.transfer_to is None else [("left", "right").index(args.transfer_to), args.transfer_fraction]
    if args.mode == "train":
        train(args)
    else:
        verify(args)


if __name__ == "__main__":
    main()
