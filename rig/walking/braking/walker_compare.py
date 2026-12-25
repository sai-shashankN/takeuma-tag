"""Compare walker checkpoints on maze starts or the open-floor task."""
import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np
import torch

from brake_nav import RIG, WalkerWorld, run_path, wp
from env import POLICY_DT, PushSchedule
from walker import CYCLE_STEPS
from walker_bank import COMMANDS, EXTRA_CYCLES, KINDS, maze_world, replay

ARENA64 = RIG / "takeuma_v4.2-arena64.xml"


def paired_counts(reference, other, games, rng, *, draws=2000):
    """Bootstrap the paired fall-rate difference, keeping each game's starts together."""
    ref, other = np.asarray(reference, dtype=bool), np.asarray(other, dtype=bool)
    _, groups, sizes = np.unique(games, axis=0, return_inverse=True, return_counts=True)
    differences = other.astype(int) - ref
    difference = float(differences.mean())
    se = interval = None
    if len(sizes) > 1:
        totals = np.bincount(groups, weights=differences)
        rates = []
        for start in range(0, draws, 128):
            sample = rng.integers(len(sizes), size=(min(128, draws - start), len(sizes)))
            rates.extend(totals[sample].sum(axis=1) / sizes[sample].sum(axis=1))
        se = float(np.std(rates, ddof=1))
        interval = [difference - 2 * se, difference + 2 * se]
    return dict(only_reference_fell=int((ref & ~other).sum()),
                only_other_fell=int((other & ~ref).sum()), both_fell=int((ref & other).sum()),
                games=len(sizes), rate_difference=difference, bootstrap_se=se, range_2se=interval)


def select_entries(bank, kinds, limit):
    selected = np.flatnonzero(np.isin(bank["kind"], kinds or KINDS))
    return selected[:limit]


def push_inputs(worlds, steps, seed):
    schedule = PushSchedule(worlds, torch.device("cpu"), seed + 1)
    schedule.reset(torch.ones(worlds, dtype=torch.bool))
    clock = torch.zeros(worlds, dtype=torch.long)
    forces = torch.empty((steps, worlds, 2))
    for i in range(steps):
        force, _ = schedule.step(clock)
        forces[i] = force
        clock += 1
    return forces


def batch_replay(args, world, bank, indices, forces, *, noise):
    for start in range(0, len(indices), world.n):
        stop = min(start + world.n, len(indices))
        if noise:
            torch.manual_seed(args.seed + start)
        yield replay(world, bank, indices[start:stop], noise,
                     None if forces is None else forces[:, start:stop])


def replay_forces(args, size):
    if args.pushes == "on" and size:
        return push_inputs(size, (COMMANDS + EXTRA_CYCLES) * CYCLE_STEPS, args.seed)
    return None


def entry_metrics(indices, metrics):
    for row, index in enumerate(indices):
        result = {name: values[row].item() for name, values in metrics.items()}
        for name in ("fall_step", "fall_cycle"):
            result[name] = result[name] or None
        for name in ("speed_mae", "turn_rate_mae"):
            if not math.isfinite(result[name]):
                result[name] = None
        yield dict(index=int(index), **result)


def compare_bank(args, bank):
    indices = select_entries(bank, args.kinds, args.limit)
    if not len(indices):
        raise ValueError("No bank entries selected")
    kinds, leads, sides = (bank[key][indices] for key in ("kind", "lead", "side"))
    groups = sorted(set(zip(kinds.tolist(), leads.tolist(), sides.tolist())))
    games = np.column_stack((bank["seed"][indices], bank["game_id"][indices]))
    forces = replay_forces(args, len(indices))
    results = []
    for path in args.walker:
        world = maze_world(path, args.device, args.seed, args.worlds)
        batches = list(batch_replay(args, world, bank, indices, forces, noise=False))
        metrics = {name: np.concatenate([batch[name] for batch in batches]) for name in batches[0]}
        falls = metrics["fell"]
        if not results:
            reference = falls
        rng = np.random.default_rng(args.seed)
        rows = []
        for kind, lead, side in groups:
            group = (kinds == kind) & (leads == lead) & (sides == side)
            count, total = int(group.sum()), int(falls[group].sum())
            row = dict(kind=kind, lead=lead, side=side, entries=count, falls=total, rate=total / count)
            if results:
                row["paired"] = paired_counts(reference[group], falls[group], games[group], rng)
            rows.append(row)
        results.append(dict(walker=str(path), groups=rows,
                            entries=list(entry_metrics(indices, metrics))))
    return dict(reference=str(args.walker[0]), bank=str(args.bank), walkers=results)


def screen(args, bank):
    indices = np.repeat(np.arange(len(bank["kind"])), args.tries)
    if len(indices):
        world = maze_world(args.walker[0], args.device, args.seed, args.worlds)
        forces = replay_forces(args, len(indices))
        outcomes = np.concatenate([batch["fell"] for batch in
                                   batch_replay(args, world, bank, indices, forces, noise=True)])
        falls = outcomes.reshape(-1, args.tries).sum(axis=1)
    else:
        falls = np.empty(0, dtype=int)
    bank["fall_share"] = falls / args.tries
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **bank)
    rows = []
    for kind, lead in sorted(set(zip(bank["kind"].tolist(), bank["lead"].tolist()))):
        group = (bank["kind"] == kind) & (bank["lead"] == lead)
        rows.append(dict(kind=kind, lead=lead, entries=int(group.sum()),
                         histogram=np.bincount(falls[group], minlength=args.tries + 1).tolist()))
    return dict(walker=str(args.walker[0]), bank=str(args.bank), output=str(args.out), tries=args.tries,
                fall_bins=list(range(args.tries + 1)), groups=rows)


@dataclass
class OpenInputs:
    commands: torch.Tensor
    changed: torch.Tensor
    forces: torch.Tensor


def open_inputs(worlds, steps, seed, device, *, pushes=True):
    rng = np.random.default_rng(seed)
    draws = rng.random((6, steps, worlds))
    v_change, w_change = draws[0] < POLICY_DT / 2.5, draws[1] < POLICY_DT / 4.
    v_change[0] = w_change[0] = True
    speed = np.where(draws[2] < .15, 0., np.where(draws[2] < .35, -.3 + .2 * draws[3], .15 + 1.3 * draws[3]))
    turn = np.where(draws[4] < .4, 0., np.where(draws[4] < .7, -1., 1.) * (.3 + .3 * draws[5]))

    def hold(values, changes):
        last = np.maximum.accumulate(np.where(changes, np.arange(steps)[:, None], 0), axis=0)
        return np.take_along_axis(values, last, axis=0)

    commands = np.stack((hold(speed, v_change), hold(turn, w_change)), axis=-1).astype(np.float32)
    changed = np.ones((steps, worlds), dtype=bool)
    changed[1:] = (commands[1:] != commands[:-1]).any(axis=-1)
    forces = push_inputs(worlds, steps, seed) if pushes else torch.zeros((steps, worlds, 2))
    return OpenInputs(torch.from_numpy(commands).to(device), torch.from_numpy(changed).to(device),
                      forces.to(device))


@torch.no_grad()
def measure_open(world, inputs):
    env = world.env
    # The recorded forces use the absolute test clock, independent of episode resets.
    env.pushes = None
    load = wp.to_torch(env.data.xfrc_applied)[:, env.rig.rider, :2]
    world.reset(torch.ones(env.num_envs, dtype=torch.bool, device=env.device), start_half=10.)
    with env.scope():
        env.contacts()
    age = torch.zeros_like(env.episode_length_buf)
    totals = torch.zeros((2, 4, 5), dtype=torch.float64, device=env.device)
    for command, changed, force in zip(inputs.commands, inputs.changed, inputs.forces):
        age.masked_fill_(changed, 0)
        v, w = command.unbind(-1)
        env.command.copy_(v)
        env.yaw_command.copy_(w)
        load.copy_(force)
        _, _, done, info = env.step(world.actor(env.get_observations()), auto_reset=False)
        fall = info["fall_cause"] != 0
        valid = torch.isfinite(env.last_speed) & torch.isfinite(env.last_yaw_rate)
        strata = torch.stack((torch.ones_like(fall), v > 1.2, v <= 0, w != 0))
        groups = torch.stack((strata, strata & (age > round(1 / POLICY_DT))))
        count = groups & valid
        totals += torch.stack((groups.sum(-1), (groups & fall).sum(-1), count.sum(-1),
                               torch.where(count, (env.last_speed - v).abs(), 0.).sum(-1),
                               torch.where(count, (env.last_yaw_rate - w).abs(), 0.).sum(-1)), dim=-1)
        age += 1
        if done.any():
            world.reset(done, start_half=10.)
            with env.scope():
                env.contacts()
    result = {}
    for category, metrics in zip(("all_steps", "settled"), totals.tolist()):
        result[category] = {}
        for name, (steps, falls, samples, v, w) in zip(("all", "fast", "nonpositive", "turning"), metrics):
            seconds = steps * POLICY_DT
            result[category][name] = dict(steps=int(steps), seconds=seconds, falls=int(falls),
                                          falls_per_second=falls / seconds if seconds else None,
                                          error_samples=int(samples), speed_mae=v / samples if samples else None,
                                          turn_rate_mae=w / samples if samples else None)
    return result


def compare_open(args):
    steps = round(args.seconds / POLICY_DT)
    inputs = open_inputs(args.worlds, steps, args.seed, args.device, pushes=args.pushes == "on")
    results = []
    for path in args.walker:
        world = WalkerWorld(args.worlds, args.device, path, args.seed, model_path=ARENA64)
        results.append(dict(walker=str(path), **measure_open(world, inputs)))
    return dict(reference=str(args.walker[0]), worlds=args.worlds, seconds=steps * POLICY_DT, walkers=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    for name in ("bank", "screen", "open"):
        sub = subs.add_parser(name)
        sub.add_argument("--walker", type=Path, nargs="+", required=True)
        sub.add_argument("--seed", type=int, default=0)
        sub.add_argument("--device", default="cuda:0")
        sub.add_argument("--name", required=True)
        sub.add_argument("--pushes", choices=("on", "off"), default="on")
        if name != "open":
            sub.add_argument("--bank", type=Path, required=True)
            sub.add_argument("--worlds", type=int, default=1024)
    subs.choices["bank"].add_argument("--kinds", nargs="+", choices=KINDS)
    subs.choices["bank"].add_argument("--limit", type=int)
    subs.choices["screen"].add_argument("--tries", type=int, default=8)
    subs.choices["screen"].add_argument("--out", type=Path, required=True)
    subs.choices["open"].add_argument("--worlds", type=int, required=True)
    subs.choices["open"].add_argument("--seconds", type=float, default=20.)
    args = parser.parse_args()
    if args.worlds < 1:
        parser.error("--worlds must be positive")
    if args.action == "bank" and args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.action == "screen" and args.tries < 1:
        parser.error("--tries must be positive")
    if args.action == "open" and (args.worlds < 1 or not math.isfinite(args.seconds) or args.seconds < POLICY_DT):
        parser.error("--worlds must be positive and --seconds must be at least one policy step")
    out = run_path(args.name)
    if torch.device(args.device).type == "cpu":
        torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    if args.action == "open":
        result = compare_open(args)
    else:
        with np.load(args.bank, allow_pickle=False) as archive:
            bank = dict(archive)
        result = (compare_bank if args.action == "bank" else screen)(args, bank)
    result.update(seed=args.seed, device=args.device, pushes=args.pushes, worlds=args.worlds)
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(out / "result.json")


if __name__ == "__main__":
    main()
