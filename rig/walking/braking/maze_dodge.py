"""Graph-based runner dodge actions and encounter measurements."""
import numpy as np
import torch

from brake_nav import SPEED_RANGE, TURN_LIMIT, wrap
from maze_chase import RUNNER, RUNNER_DIM, WidenedLinear, load_policy, make_net, rider_delta

DUO_POLICY = "maze_chase_runner_duo"


def path_distance(game):
    grid = game.chaser_grid
    runner, chaser = (grid.rider_cells(r.world.pose()[:, :2])[1] for r in game.riders)
    return grid.bfs[chaser, runner]


def threat(game, distance=20.):
    return path_distance(game) <= distance


class DodgeBand:
    def __init__(self, on=20., off=28.):
        self.on, self.off = on, off
        self.mode = None

    def advance(self, game, reset=None):
        self.distance = path_distance(game)
        start = self.distance <= self.on
        if self.mode is None:
            self.mode, self.switched = start, torch.zeros_like(start)
        else:
            mode = start | (self.mode & (self.distance <= self.off))
            if reset is not None:
                mode = torch.where(reset, start, mode)
            self.switched = mode != self.mode
            if reset is not None:
                self.switched &= ~reset
            self.mode = mode
        return self.mode


class DodgeLinear(WidenedLinear):
    def forward(self, obs):
        base = self.forward_base(obs[..., :-1], self.weight[:, :-1])
        return base + torch.nn.functional.linear(obs[..., -1:], self.weight[:, -1:])


@torch.no_grad()
def widen_dodger(net):
    for model in (net.actor, net.critic):
        old = model[0]
        new = DodgeLinear(RUNNER_DIM + 1, old.out_features, device=old.weight.device, dtype=old.weight.dtype)
        new.weight[:, :-1].copy_(old.weight)
        new.weight[:, -1].zero_()
        new.bias.copy_(old.bias)
        model[0] = new
    return net


def with_mode(obs, mode):
    return torch.cat((obs, mode[:, None]), dim=-1)


class DuoRunner:
    def __init__(self, collector, dodger, on=20., off=28.):
        self.collector = collector.requires_grad_(False).eval()
        self.dodger = dodger
        self.on, self.off = on, off

    def __call__(self, obs, mode):
        return torch.where(mode[:, None], self.dodger.actor(with_mode(obs, mode)), self.collector(obs))

    def save(self, path, points, iteration):
        torch.save(dict(policy=DUO_POLICY, collector=self.collector.state_dict(),
                        dodger=self.dodger.state_dict(), on=self.on, off=self.off,
                        points=points, round=iteration), path)


def load_runner(path, device, *, saved=None):
    if saved is None:
        saved = torch.load(path, map_location=device, weights_only=True)
    if saved.get("policy") != DUO_POLICY:
        return load_policy(path, RUNNER, device, saved=saved)
    collector = make_net(RUNNER).to(device).actor
    collector.load_state_dict(saved["collector"])
    dodger = widen_dodger(make_net(RUNNER).to(device))
    dodger.load_state_dict(saved["dodger"])
    return DuoRunner(collector, dodger, saved["on"], saved["off"])


class ModeStats:
    def __init__(self, game):
        self.totals = torch.zeros((2, 4), dtype=torch.float64, device=game.device)
        self.switches = torch.zeros((), dtype=torch.long, device=game.device)

    def add(self, band, info, active=None):
        active = torch.ones_like(band.mode) if active is None else active
        values = torch.stack((torch.ones_like(band.mode), info["duration"], info["collected"],
                              info["measured"][RUNNER, :, 0]), dim=-1)
        for i, mask in enumerate((~band.mode, band.mode)):
            self.totals[i] += values[mask & active].sum(0, dtype=self.totals.dtype)
        self.switches += (band.switched & active).sum()

    def row(self):
        collector, dodger = self.totals.tolist()
        seconds = collector[1] + dodger[1]
        decisions = collector[0] + dodger[0]
        result = dict(dodge_share=dodger[0] / decisions if decisions else None,
                      switches_per_minute=60 * int(self.switches) / seconds if seconds else None)
        for name, (count, duration, points, speed) in zip(("collector", "dodger"), (collector, dodger)):
            result[name] = dict(points_per_minute=60 * points / duration if duration else None,
                                mean_speed=speed / count if count else None)
        return result


class Dodger:
    def __init__(self, game, *, runner_speed=1., chaser_speed=1., lead=1.5, spare=3.,
                 turn_rate=.5, turn_threshold=.6):
        grid = game.grid
        size = len(grid.cells)
        neighbours = np.full((size, 4), -1)
        for node, edges in enumerate(grid.edges):
            for adjacent, direction in edges:
                neighbours[node, direction] = adjacent
        self.neighbours = grid.tensor(neighbours, torch.long)
        self.runner_distance = grid.tensor(grid.distance)
        # Require a shorter continuation than retracing the hop and starting over with an unpriced turn.
        continues = grid.distance[np.maximum(neighbours, 0)] < grid.cell + grid.distance[:, None, :]
        self.valid_hops = grid.tensor((neighbours >= 0)[..., None] & continues, torch.bool)
        self.chaser_time = game.chaser_grid.bfs[:, :size] / chaser_speed
        self.points = grid.tensor(grid.point_nodes, torch.long)
        self.headings = grid.tensor(np.arange(4) * np.pi / 2)
        self.speed, self.lead, self.spare = runner_speed, lead, spare
        self.turn_rate, self.turn_threshold = turn_rate, turn_threshold

    def __call__(self, game, mask=None):
        grid = game.grid
        runner, chaser = (r.world.pose() for r in game.riders)
        live = game.live
        if mask is not None:
            runner, chaser, live = runner[mask], chaser[mask], live[mask]
        _, rn, _ = grid.rider_cells(runner[:, :2])
        _, cn, _ = game.chaser_grid.rider_cells(chaser[:, :2])
        chaser_time = self.chaser_time[cn]
        turn = wrap(self.headings - runner[:, 2:3]).abs()
        turn_time = turn / self.turn_rate * (turn > self.turn_threshold)
        neighbours = self.neighbours[rn]
        travel = self.runner_distance[neighbours.clamp_min(0)] / self.speed
        arrival = (turn_time + grid.cell / self.speed)[..., None] + travel
        arrival.masked_fill_(~self.valid_hops[rn], torch.inf)
        runner_time, first_step = arrival.min(1)
        own = torch.zeros_like(runner_time, dtype=torch.bool).scatter_(1, rn[:, None], True)
        runner_time.masked_fill_(own, 0.)
        first_step.masked_fill_(own, 4)
        margin = chaser_time - runner_time

        safe_points = live & (margin[:, self.points] > self.spare)
        point_time, point = runner_time[:, self.points].masked_fill(~safe_points, torch.inf).min(1)
        escape_time, escape = chaser_time.masked_fill((margin < self.lead) | own, -torch.inf).max(1)
        fallback = margin.masked_fill(own, -torch.inf).argmax(1)
        target = torch.where(point_time.isfinite(), self.points[point],
                             torch.where(escape_time > 0, escape, fallback))
        step = first_step.gather(1, target[:, None]).squeeze(1)
        aim = grid.centres_t[rn] + grid.vectors[step] * grid.cell
        delta = rider_delta(grid, runner[:, :2], aim)
        error = wrap(torch.atan2(delta[:, 1], delta[:, 0]) - runner[:, 2])
        speed = self.speed * (1 - error.abs() / 1.2).clamp(0., 1.).pow(1.5)
        lo, hi = SPEED_RANGE
        return torch.stack((2 * (speed - lo) / (hi - lo) - 1, error / TURN_LIMIT), -1).clamp(-.999, .999).atanh()


def dodge_metrics(pose, measured, cmd, active, *, centres, distance, edges):
    """Measure encounters from decision-major logs [decision, side, game, component]."""
    neighbours = np.full((len(centres), 4), -1)
    headings = np.zeros_like(neighbours, dtype=float)
    for node, adjacent in enumerate(edges):
        for slot, (target, direction) in enumerate(adjacent):
            neighbours[node, slot] = target
            headings[node, slot] = direction * np.pi / 2

    def wrapped(angle):
        return (angle + np.pi) % (2 * np.pi) - np.pi

    encounters = turned = 0
    straight_speeds = [[], []]
    for game, keep in enumerate(active.T):
        positions = pose[keep, :, game]
        if not len(positions):
            continue
        # The reference assigns nodes by closest centre, including positions outside a corridor.
        nodes = ((positions[:, :, None, :2] - centres) ** 2).sum(-1).argmin(-1)
        runner, chaser = nodes.T
        path = distance[chaser, runner]
        actual, command = measured[keep, :, game], cmd[keep, :, game]
        straight = (np.abs(actual[..., 1]) < .08) & (np.abs(command[..., 1]) < .1) & (path[:, None] < 15.)
        for side, speeds in enumerate(straight_speeds):
            speeds.append(actual[:, side, 0][straight[:, side]])

        yaw = positions[:, 0, 2]
        candidates = neighbours[runner]
        error = np.abs(wrapped(headings[runner] - yaw[:, None]))
        direction = np.where(candidates >= 0, error, np.inf).argmin(1)
        step = candidates[np.arange(len(runner)), direction]
        front = (path < 14.) & (step >= 0) & (distance[chaser, step] < path)
        starts = np.flatnonzero(front & ~np.r_[False, front[:-1]])
        encounters += len(starts)
        for start in starts:
            turned += int(np.abs(wrapped(yaw[start:start + 11] - yaw[start])).max() > 2.2)

    def mean_speed(parts):
        return float(np.concatenate(parts).mean()) if any(map(len, parts)) else None

    return dict(front_encounters=encounters, turned=turned, turned_share=turned / encounters if encounters else None,
                runner_straight_speed=mean_speed(straight_speeds[0]), chaser_straight_speed=mean_speed(straight_speeds[1]))
