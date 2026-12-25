"""Record maze cycle starts and replay their walker commands."""
import argparse
from collections import Counter, deque
from dataclasses import dataclass, field
import json
import math
from pathlib import Path

import numpy as np
import torch

from brake_nav import DEFAULT_CHECKPOINT, SPEED_RANGE, TURN_LIMIT, WalkerWorld, mjw, wp
from env import DECIMATION
from maze_chase import CHASER, MODEL, RUNNER, SIDES, MazeChase, load_policy
from maze_dodge import DodgeBand, DuoRunner, load_runner
from maze_grid import PORTAL_X, MazeGrid

COMMANDS = 12
EXTRA_CYCLES = 3
KINDS = ("fall", "touch", "plain")

DATA_FIELDS = ("qpos", "qvel", "ctrl", "time", "qacc_warmstart", "act", "qfrc_applied",
               "xfrc_applied", "eq_active")
CLOCK_FIELDS = ("last_action", "clock_steps", "rate", "since_command", "last_rhythm_action",
                "episode_length_buf", "command", "yaw_command", "target_heading", "travel")
WARP_FIELDS = ("dwell", "contact_state", "loads", "body_hit", "cause", "tunnel_wraps", "phase_moments")
TURN_FIELDS = ("filtered_rate", "rates", "seg_steps", "level_at_reset")


def state_arrays(env):
    for name in DATA_FIELDS:
        arr = getattr(env.data, name)
        if all(arr.shape):
            yield name, wp.to_torch(arr)
    for name in CLOCK_FIELDS:
        arr = getattr(env, name)
        if arr is not None:
            yield name, arr
    for name in WARP_FIELDS:
        arr = getattr(env, name)
        if arr is not None:
            yield name, wp.to_torch(arr)
    if env.curriculum is not None:
        for name in TURN_FIELDS:
            yield "turn_" + name, getattr(env.curriculum, name)


def snapshot(env):
    """Copy each world's continuation state on the environment device."""
    state = {name: arr.detach().clone() for name, arr in state_arrays(env)}
    for name in ("last_speed", "last_yaw_rate"):
        value = getattr(env, name, None)
        state[name] = value.detach().clone() if value is not None else torch.zeros_like(env.command)
    return state


class CycleSnapshot:
    """Keep cycle starts on-device and transfer selected rows in one operation."""

    def __init__(self, env):
        state = snapshot(env)
        self.schema = [(name, values.shape[1:], values.dtype) for name, values in state.items()]
        self.bytes = torch.cat([values.reshape(env.num_envs, -1).contiguous().view(torch.uint8)
                                for values in state.values()], dim=1)
        self.selected = []

    def copy_selected(self):
        if not self.selected:
            return
        rows = self.bytes[[row for row, _ in self.selected]].cpu()
        start = 0
        for name, shape, dtype in self.schema:
            width = math.prod(shape) * dtype.itemsize
            # Clone the byte slice to align it for the original element type.
            values = rows[:, start:start + width].flatten().clone().view(dtype).reshape(len(rows), *shape).numpy()
            for row, (_, entry) in zip(values, self.selected):
                entry.state[name] = row.copy()
            start += width
        self.selected.clear()


def restore(env, mask, state):
    """Restore packed state rows into selected worlds in mask order."""
    mask = torch.as_tensor(mask, dtype=torch.bool, device=env.device)
    if mask.shape != (env.num_envs,):
        raise ValueError("Mask must have one value per destination world")
    lanes = mask.nonzero(as_tuple=True)[0]
    if len(lanes) != len(state["qpos"]):
        raise ValueError("State must have one row for each selected world")
    if not len(lanes):
        return
    with env.scope():
        mjw.reset_data(env.model, env.data, wp.from_torch(mask))
        for name, target in state_arrays(env):
            if name in state:
                target.index_copy_(0, lanes, torch.as_tensor(state[name], dtype=target.dtype, device=env.device))
        mjw.forward(env.model, env.data)
        if "loads" not in state:
            env.contacts()
    for name in ("last_speed", "last_yaw_rate"):
        if name in state:
            if not hasattr(env, name):
                setattr(env, name, torch.zeros_like(env.command))
            getattr(env, name).index_copy_(0, lanes, env.tensor(state[name]))


@wp.kernel
def wall_hits(count: wp.array[int], geoms: wp.array[wp.vec2i], worlds: wp.array[int],
              distances: wp.array[float], walls: wp.array[bool], touched: wp.array[int]):
    i = wp.tid()
    if i < count[0] and distances[i] < 0.:
        g = geoms[i]
        if (g[0] >= 0 and walls[g[0]]) or (g[1] >= 0 and walls[g[1]]):
            wp.atomic_max(touched, worlds[i], 1)


class WallTouches:
    def __init__(self, env):
        self.env = env
        model = env.rig.model
        with env.scope():
            self.walls = wp.array(["wall" in model.geom(i).name for i in range(model.ngeom)], dtype=bool)
            self.touched = wp.zeros(env.num_envs, dtype=int)

    def step(self):
        """Whether each world has a penetrating wall contact on this policy step."""
        env, data = self.env, self.env.data
        with env.scope():
            self.touched.zero_()
            wp.launch(wall_hits, data.naconmax, inputs=[data.nacon, data.contact.geom, data.contact.worldid,
                                                       data.contact.dist, self.walls, self.touched])
        return wp.to_torch(self.touched) != 0


def set_game_pushes(game, enabled):
    if not enabled:
        for world in game.worlds:
            world.env.pushes = None


@dataclass
class Entry:
    state: dict
    started: int
    kind: str
    lead: int
    commands: list = field(default_factory=list)
    fell: bool = False
    pushed_before_fall: bool = False


class RiderStarts:
    """Keep five state boundaries and only retain older starts selected for the bank."""

    def __init__(self, game, seed, side, entries, counters):
        self.game, self.seed, self.side = game, seed, side
        self.entries, self.counters = entries, counters
        self.history = deque(maxlen=5)
        self.commands = deque(maxlen=5)
        self.pending = []
        self.quiet = 0

    def add(self, cycle, state, command, *, plain, touch, fell, ended, excluded, pushed=False):
        self.history.append((cycle, state, excluded))
        self.commands.append(command)
        for entry in self.pending:
            entry.commands.append(command)

        def select(kind, lead):
            if lead >= len(self.history):
                return
            started, start, drop = self.history[-1 - lead]
            if drop:
                self.counters[f"dropped_chaser_{kind}"] += 1
                return
            entry = Entry({}, started, kind, lead, list(self.commands)[-1 - lead:])
            if isinstance(start, tuple):
                capture, row = start
                capture.selected.append((row, entry))
            else:
                entry.state = {name: value.copy() for name, value in start.items()}
            self.pending.append(entry)

        if plain:
            select("plain", 0)
        if fell:
            for lead in (2, 3, 4):
                select("fall", lead)
        elif touch and self.quiet >= 5:
            for lead in (1, 2):
                select("touch", lead)
        self.quiet = 0 if touch else self.quiet + 1
        keep = []
        for entry in self.pending:
            if entry.kind == "touch" and fell:
                continue
            if ended or len(entry.commands) == COMMANDS:
                entry.fell = fell
                entry.pushed_before_fall = fell and pushed
                self.entries.append((entry, self.side, self.game, self.seed))
            else:
                keep.append(entry)
        self.pending = keep
        if ended:
            self.history.clear()
            self.commands.clear()


def near_cells(xy, centres, cell_width):
    delta = (torch.abs(xy[:, None] - centres) - cell_width / 2).clamp_min(0)
    return (delta.square().sum(dim=-1) <= 9.).any(dim=1)


def pack(entries, example):
    bank = {"state_" + field: np.stack([entry.state[field] for entry, *_ in entries])
            if entries else values[:0].cpu().numpy().copy() for field, values in example.items()}
    bank["commands"] = np.zeros((len(entries), COMMANDS, 2), dtype=np.float32)
    for i, (entry, *_) in enumerate(entries):
        bank["commands"][i, :len(entry.commands)] = entry.commands
    columns = dict(kind=([e.kind for e, *_ in entries], "U5"),
                   lead=([e.lead for e, *_ in entries], int),
                   n_commands=([len(e.commands) for e, *_ in entries], int),
                   fell=([e.fell for e, *_ in entries], bool),
                   pushed_before_fall=([e.pushed_before_fall for e, *_ in entries], bool),
                   cycle=([e.started for e, *_ in entries], int),
                   side=([side for _, side, _, _ in entries], "U6"),
                   game_id=([game for _, _, game, _ in entries], int),
                   seed=([seed for _, _, _, seed in entries], int))
    bank.update({name: np.asarray(values, dtype=dtype) for name, (values, dtype) in columns.items()})
    return bank


@torch.no_grad()
def record(args):
    if torch.device(args.device).type == "cpu":
        torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    runner = load_runner(args.runner, args.device)
    chaser = load_policy(args.chaser, CHASER, args.device).eval()
    band = DodgeBand(runner.on, runner.off) if isinstance(runner, DuoRunner) else None
    if band is None:
        runner.eval()
    game = MazeChase(args.games, args.device, args.walker, args.seed, 10)
    set_game_pushes(game, args.pushes == "on")
    entries, fall_events, counters = [], [], Counter()
    starts = [[RiderStarts(i, args.seed, side, entries, counters) for i in range(game.n)] for side in SIDES]
    captures = deque(maxlen=5)
    touches = [WallTouches(world.env) for world in game.worlds]
    first_touch = torch.empty((2, game.n), dtype=torch.long, device=game.device)
    policy_steps = game.runner.cycle_steps
    applied = torch.empty((2, policy_steps, game.n), dtype=torch.bool, device=game.device)
    last_push = torch.full_like(first_touch, -10**9)
    step_number = [0, 0]
    step_ticks = DECIMATION * torch.arange(1, policy_steps + 1, device=game.device)[:, None]
    chaser_grid = game.chaser_grid
    closed = chaser_grid.tensor(chaser_grid.centres[np.r_[chaser_grid.box, chaser_grid.door]])

    def wrap_step(step, detector, side):
        env = detector.env
        force = wp.to_torch(env.data.xfrc_applied)[:, env.rig.rider, :2]

        def wrapped(*a, **kw):
            result = step(*a, **kw)
            i = step_number[side]
            tick = (i + 1) * DECIMATION
            touched = detector.step()
            first_touch[side].masked_fill_(touched & (first_touch[side] > game.steps), tick)
            applied[side, i] = (force != 0).any(dim=-1)
            step_number[side] += 1
            return result
        return wrapped

    for side, detector in enumerate(touches):
        detector.env.step = wrap_step(detector.env.step, detector, side)
    active = torch.ones(game.n, dtype=torch.bool, device=game.device)
    cycle = 0
    while active.any():
        states = tuple(CycleSnapshot(world.env) for world in game.worlds)
        captures.append(states)
        xy = game.chaser.world.pose()[:, :2]
        excluded = near_cells(xy, closed, chaser_grid.cell)
        first_touch.fill_(game.steps + 1)
        step_number[:] = [0, 0]
        obs = game.obs()
        runner_raw = (runner(obs[RUNNER], band.advance(game)) if band
                      else runner.actor(obs[RUNNER][:, :runner.actor[0].in_features].contiguous()))
        _, done, info = game.step((runner_raw, chaser.actor(obs[CHASER])))
        end = info["end_tick"]
        hit = first_touch <= end
        falls = info["causes"] != 0
        # Forces are held over a policy step. Count a force applied before the
        # terminal physics tick, including a partial final policy step.
        force_start = step_ticks - DECIMATION
        newest = torch.where(applied & (force_start < end), cycle * game.steps +
                             torch.minimum(step_ticks, end), -10**9).amax(1)
        last_push = torch.maximum(last_push, newest)
        pushed = cycle * game.steps + end - last_push <= round(1. / game.dt)
        capped = args.max_cycles is not None and cycle + 1 >= args.max_cycles
        data = torch.column_stack((active, done, excluded, hit.T, falls.T, pushed.T,
                                   *(r.history[:, 0] for r in game.riders), end)).cpu().numpy()
        for i in np.flatnonzero(data[:, 0]):
            for side in (RUNNER, CHASER):
                fell, had_push = bool(data[i, 5 + side]), bool(data[i, 7 + side])
                starts[side][i].add(cycle, (states[side], i), data[i, 9 + 2 * side:11 + 2 * side].copy(),
                                    plain=rng.random() < .01, touch=bool(data[i, 3 + side]),
                                    fell=fell, ended=bool(data[i, 1]) or capped,
                                    excluded=side == CHASER and bool(data[i, 2]), pushed=had_push)
                if fell:
                    fall_events.append((i, args.seed, SIDES[side], cycle, int(data[i, -1]), had_push))
            counters["game_cycles"] += 1
        for pair in captures:
            for capture in pair:
                capture.copy_selected()
        active &= ~done
        cycle += 1
        if capped:
            counters["capped_games"] = int(active.sum())
            break
        if active.any():
            game.reset(~active)
    bank = pack(entries, snapshot(game.runner.world.env))
    event_schema = (("game_id", int), ("seed", int), ("side", "U6"), ("cycle", int),
                    ("end_tick", int), ("pushed", bool))
    for column, (name, dtype) in enumerate(event_schema):
        bank[f"event_fall_{name}"] = np.asarray([event[column] for event in fall_events], dtype=dtype)
    bank["record_pushes"] = np.asarray(args.pushes)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **bank)
    result = dict(games=args.games, game_cycles=counters["game_cycles"], pushes=args.pushes,
                  falls=len(fall_events), falls_after_push=int(bank["event_fall_pushed"].sum()),
                  capped_games=counters["capped_games"], entries=len(entries),
                  kinds={kind: int((bank["kind"] == kind).sum()) for kind in KINDS},
                  dropped_chaser={kind: counters[f"dropped_chaser_{kind}"] for kind in KINDS})
    print(json.dumps(result, indent=2))


def maze_world(checkpoint, device, seed, worlds=1):
    grid = MazeGrid(device)
    return WalkerWorld(worlds, device, checkpoint, seed, model_path=MODEL,
                       tunnel=(PORTAL_X, grid.tunnel_south, grid.tunnel_north))


@torch.no_grad()
def replay(world, bank, indices, noise, pushes):
    """Replay packed indices in parallel. Forces have shape (steps, entries, 2)."""
    indices = np.asarray(indices, dtype=int)
    size = len(indices)
    if not 0 < size <= world.n:
        raise ValueError("Replay needs between one and world.n entries")
    env = world.env
    env.pushes = None
    padding = np.r_[indices, np.repeat(indices[-1], world.n - size)]
    state = {key[6:]: arr[padding] for key, arr in bank.items() if key.startswith("state_")}
    restore(env, torch.ones(world.n, dtype=torch.bool, device=env.device), state)
    counts = torch.as_tensor(bank["n_commands"][padding], device=env.device)
    commands = env.tensor(bank["commands"][padding])
    cycles = int(bank["n_commands"][indices].max()) + EXTRA_CYCLES
    if pushes is not None:
        needed = cycles * world.cycle_steps
        if pushes.ndim != 3 or pushes.shape[0] < needed or pushes.shape[1:] != (size, 2):
            raise ValueError("Push forces must cover all replay steps and entries")
        pushes = torch.as_tensor(pushes[:needed], device=env.device)
    load = wp.to_torch(env.data.xfrc_applied)[:, env.rig.rider, :2]
    load.zero_()
    touches = getattr(world, "bank_wall_touches", None)
    if touches is None:
        touches = world.bank_wall_touches = WallTouches(env)
    lanes = torch.arange(world.n, device=env.device)
    live = lanes < size
    errors = torch.zeros((world.n, 2), device=env.device)
    steps, clean, wall_steps, fall_step = torch.zeros((4, world.n), dtype=torch.long, device=env.device)
    step = 0
    for cycle in range(cycles):
        live &= cycle < counts + EXTRA_CYCLES
        command = commands[lanes, (counts - 1).clamp(max=cycle)]
        env.command.copy_(torch.where(live, command[:, 0].clamp(*SPEED_RANGE), 0.))
        env.yaw_command.copy_(torch.where(live, command[:, 1].clamp(-TURN_LIMIT, TURN_LIMIT), 0.))
        obs = env.get_observations()
        for _ in range(world.cycle_steps):
            if pushes is not None:
                load[:size].copy_(torch.where(live[:size, None], pushes[step], 0.))
            action = world.actor(obs, stochastic_output=noise)
            obs, _, _, extra = env.step(action, auto_reset=False)
            step += 1
            motion = world.motion()[:, :2]
            hit = touches.step() & live
            valid = live & ~hit & torch.isfinite(motion).all(dim=1)
            errors += torch.where(valid[:, None], (motion - command).abs(), 0.)
            clean += valid
            wall_steps += hit
            steps += live
            fell = live & (extra["fall_cause"] != 0)
            fall_step.masked_fill_(fell, step)
            live &= ~fell
    speed, turn = (errors / clean[:, None].clamp_min(1)).T
    rows = torch.stack((fall_step, steps, wall_steps, clean)).T[:size].cpu().numpy()
    means = torch.stack((speed, turn)).T[:size].cpu().numpy()
    fall_step, steps, wall_steps, clean = rows.T
    return dict(fell=fall_step != 0, fall_step=fall_step,
                fall_cycle=(fall_step + world.cycle_steps - 1) // world.cycle_steps,
                steps=steps, wall_touch_steps=wall_steps, clean_steps=clean,
                speed_mae=np.where(clean > 0, means[:, 0], np.nan),
                turn_rate_mae=np.where(clean > 0, means[:, 1], np.nan))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    rec = sub.add_parser("record")
    rec.add_argument("--runner", type=Path, required=True)
    rec.add_argument("--chaser", type=Path, required=True)
    rec.add_argument("--walker", type=Path, default=DEFAULT_CHECKPOINT)
    rec.add_argument("--games", type=int, required=True)
    rec.add_argument("--seed", type=int, default=0)
    rec.add_argument("--device", default="cuda:0")
    rec.add_argument("--out", type=Path, required=True)
    rec.add_argument("--max-cycles", type=int)
    rec.add_argument("--pushes", choices=("on", "off"), default="on")
    args = parser.parse_args()
    if args.games < 1 or (args.max_cycles is not None and args.max_cycles < 1):
        parser.error("--games and --max-cycles must be positive")
    record(args)
