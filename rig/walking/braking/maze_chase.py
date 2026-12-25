"""Two independent walkers sharing the maze game state."""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from brake_nav import (ActorCritic, CYCLE_S, DEFAULT_CATCH_RADIUS, DEFAULT_CHECKPOINT, HISTORY, RUNS,
                       SPEED_RANGE, TURN_LIMIT, WalkerWorld, command_from, local_velocity, wp, wrap)
from maze_grid import DIRECTIONS, MAZE, MODEL, PERIOD_X, PORTAL_X, TUNNEL_ROW, WINDOW, MazeGrid
from maze_nav import GAMMA, OBS_DIM, MazeGame, load_nav
from runner_nav import RunnerGame

CHASER_MODEL = MODEL.with_name("takeuma_v4.2-maze-chaser.xml")
RUNNER_DIM = OBS_DIM + 10
CHASER_DIM = 2 * HISTORY + 6 + 3 * WINDOW ** 2 + 16 + 11 + 3 + 8 + 4
RUNNER, CHASER = range(2)
SIDES = ("runner", "chaser")
ONGOING, CAUGHT, COMPLETED, RUNNER_FELL, CHASER_FELL, TIMEOUT = range(6)
OUTCOMES = ("ongoing", "caught", "completed", "runner_fell", "chaser_fell", "timeout")
PARTS = ("points", "shaping", "time", "scrape", *OUTCOMES[1:], "fall_safety")


class ChaserGrid(MazeGrid):
    """Extend the existing runner graph and reuse its geometric observations."""
    def __init__(self, runner):
        self.__dict__.update(runner.__dict__)
        meta = json.loads((MAZE / "maze.json").read_text())
        self.box = np.arange(len(runner.cells), len(runner.cells) + len(meta["chaser_box"]))
        self.cells = runner.cells + list(map(tuple, self.rc(np.array(meta["chaser_box"] + meta["door"]))))
        self.node = {cell: i for i, cell in enumerate(self.cells)}
        self.door = np.arange(self.box[-1] + 1, len(self.cells))
        self.centres = self.xy(np.array(self.cells)).astype(np.float32)
        self.edges = [edges.copy() for edges in runner.edges] + [[] for _ in (*self.box, *self.door)]
        size, old = len(self.cells), len(runner.cells)
        self.distance = np.full((size, size), np.inf, dtype=np.float32)
        self.distance[:old, :old] = runner.distance
        np.fill_diagonal(self.distance, 0.)
        for i in range(old, size):
            r, c = self.cells[i]
            for direction, (dr, dc) in enumerate(DIRECTIONS):
                j = self.node.get((r + dr, c + dc))
                if j is None:
                    continue
                self.edges[i].append((j, direction))
                if j < old:
                    self.edges[j].append((i, (direction + 2) % 4))
                    self.edges[j].sort(key=lambda edge: edge[1])
                self.distance[i, j] = self.distance[j, i] = self.cell
        # The existing all-pairs matrix already accounts for all runner-only paths.
        # Close the extended matrix through the new cells and their corridor neighbours.
        entrances = {j for i in range(old, size) for j, _ in self.edges[i] if j < old}
        for via in (*sorted(entrances), *range(old, size)):
            np.minimum(self.distance, self.distance[:, via, None] + self.distance[via], out=self.distance)
        self.first = np.full((size, size), 4, dtype=np.int8)
        self.headings = np.full((size, 4), np.nan, dtype=np.float32)
        for i, edges in enumerate(self.edges):
            self.headings[i, :len(edges)] = [d * np.pi / 2 for _, d in edges]
            for j, d in reversed(edges):
                self.first[i, np.isfinite(self.distance[j]) & (self.distance[i] == self.distance[j] + self.cell)] = d
        self.degree = np.isfinite(self.headings).sum(-1)
        self.point_distance = self.distance[:, self.point_nodes]
        table = runner.cell_nodes.cpu().numpy().copy()
        for index in range(old, size):
            table[self.cells[index]] = index
        rc = np.moveaxis(np.indices(table.shape), 0, -1)
        nearest = ((self.xy(rc)[..., None, :] - self.centres) ** 2).sum(-1).argmin(-1)
        self.cell_nodes = self.tensor(table, torch.long)
        self.fallback = self.tensor(np.where(table >= 0, table, nearest), torch.long)
        self.point_by_node = self.tensor(np.pad(runner.point_by_node.cpu().numpy(), (0, size - old),
                                                constant_values=self.point_count), torch.long)
        self.centres_t = self.tensor(self.centres)
        self.distances_t = self.tensor(self.point_distance)
        self.first_t = self.tensor(self.first[:, self.point_nodes], torch.long)
        self.wall_cells = self.tensor([[char == "#" for char in row] for row in self.layout], torch.bool)
        self.bfs = self.tensor(self.distance)
        self.directions = self.tensor(self.first, torch.long)
        self.in_box = self.tensor(np.isin(np.arange(size), self.box), torch.bool)


def rider_delta(grid, source, target):
    delta = target - source
    tunnel = (grid.rc(source)[..., 0] == TUNNEL_ROW) & (grid.rc(target)[..., 0] == TUNNEL_ROW)
    dx = delta[..., 0]
    return torch.stack((torch.where(tunnel, (dx + PORTAL_X).remainder(PERIOD_X) - PORTAL_X, dx),
                        delta[..., 1]), -1)


def fall_ticks(trace):
    causes = (trace[..., 4] != 0) | ~trace[..., :2].isfinite().all(-1)
    ticks = torch.arange(len(trace), device=trace.device)[:, None]
    return torch.where(causes, ticks, len(trace)).amin(0)


def first_event(grid, runner, chaser, completion, *, solo=False):
    ticks = torch.arange(len(runner), device=runner.device)[:, None]
    never = len(runner)
    if solo:
        catch = chaser_fall = torch.full_like(completion, never)
    else:
        distance = rider_delta(grid, runner[..., :2], chaser[..., :2]).square().sum(-1)
        catch = torch.where(distance <= DEFAULT_CATCH_RADIUS ** 2, ticks, never).amin(0)
        chaser_fall = fall_ticks(chaser)
    candidates = torch.stack((catch, fall_ticks(runner), chaser_fall, completion))
    priority = ticks.new_tensor((0, 1, 2, 3))[:, None]
    key = (candidates * len(priority) + priority).amin(0)
    tick, event = key // len(priority), key % len(priority)
    codes = ticks.new_tensor((CAUGHT, RUNNER_FELL, CHASER_FELL, COMPLETED))
    return torch.where(tick < never, codes[event], ONGOING), tick.clamp_max(never - 1)


def reward_parts(collected, remaining, outcome, phi0, phi1, teleports, scrapes, motion, k, *,
                 runner_fall_extra=1., runner_wall_cost=.2, runner_time_cost=.03,
                 chaser_time_cost=0., chaser_timeout=.5):
    """Return [side, game, part], with paired shared payoffs except for configurable chaser timeouts."""
    points = collected.to(motion.dtype)
    shaping = .03 * (GAMMA * phi1 - phi0)
    shaping = shaping.masked_fill(torch.stack(((collected > 0) | teleports[RUNNER], teleports.any(0))), 0.)
    v, w = motion.unbind(-1)
    loss = 1.5 * k + 10
    core = torch.stack((-loss * (outcome == CAUGHT), .5 * k * (outcome == COMPLETED),
                        -loss * (outcome == RUNNER_FELL), (remaining + .5 * k) * (outcome == CHASER_FELL),
                        -.5 * loss * (outcome == TIMEOUT)), -1)
    chaser_core = -core
    if chaser_timeout != .5:
        chaser_core[:, -1].masked_fill_(outcome == TIMEOUT, chaser_timeout * loss)
    own_fall = torch.stack((outcome == RUNNER_FELL, outcome == CHASER_FELL))
    safety = -.25 * (20. + 12. * v.square() + 40. * (v * w).abs()) * own_fall
    if runner_fall_extra != 1.:
        safety[RUNNER] *= runner_fall_extra
    # Keep the default chaser time component at positive zero.
    time = torch.stack((torch.full_like(points, -runner_time_cost),
                        torch.full_like(points, 0. - chaser_time_cost)))
    wall = -.2 * scrapes
    if runner_wall_cost != .2:
        wall[RUNNER] = -runner_wall_cost * scrapes[RUNNER]
    individual = torch.stack((torch.stack((points, -points)), shaping, time, wall), -1)
    return torch.cat((individual, torch.stack((core, chaser_core)), safety[..., None]), -1)


class MazeRider:
    place = MazeGame.place
    obs = MazeGame.obs
    point_distances = MazeGame.point_distances
    point_candidates = MazeGame.point_candidates
    potential = MazeGame.potential
    collections = MazeGame.collections

    def __init__(self, game, grid, model, checkpoint, seed, record):
        self.grid, self.n, self.device, self.k = grid, game.n, game.device, game.k
        self.t, self.limit, self.live = game.t, game.limit, game.live
        self.world = WalkerWorld(game.n, game.device, checkpoint, seed, model_path=model, trace_physics=True,
                                 trace_qpos=record, tunnel=(PORTAL_X, grid.tunnel_south, grid.tunnel_north))
        env = self.world.env
        self.base = env.base_qpos
        self.cycle_steps = self.world.cycle_steps
        self.qpos = wp.to_torch(env.data.qpos)
        self.qpos_trace = wp.to_torch(env.qpos_trace) if record else None
        self.wraps = wp.to_torch(env.tunnel_wraps)
        self.velocity = wp.to_torch(env.data.qvel)[:, env.rig.base_dof:env.rig.base_dof + 2]
        self.history = grid.tensor(np.zeros((self.n, HISTORY, 2)))
        self.measured = torch.zeros_like(self.history[:, 0])
        self.command_scale = grid.tensor([SPEED_RANGE[1], TURN_LIMIT])
        self.teleported = torch.zeros_like(self.t, dtype=torch.bool)

    def reset(self, mask, starts, *, noisy=True):
        self.place(mask, starts, noisy=noisy)
        self.teleported[mask] = False
        self.history[mask] = 0.
        self.measured[mask] = self.world.motion()[mask, :2]


class MazeChase:
    def __init__(self, n, device, checkpoint, seed, k, *, record=0, solo=False,
                 close_starts=0., runner_fall_extra=1., runner_wall_cost=.2, runner_time_cost=.03,
                 chaser_time_cost=0., chaser_timeout=.5):
        from env import DECIMATION, DT

        self.n, self.device, self.k, self.solo = n, torch.device(device), k, solo
        if not 0. <= close_starts <= 1.:
            raise ValueError("close_starts must be in [0, 1]")
        self.close_starts = 0. if solo else close_starts
        self.runner_fall_extra = runner_fall_extra
        self.runner_wall_cost = runner_wall_cost
        self.runner_time_cost = runner_time_cost
        self.chaser_time_cost = chaser_time_cost
        self.chaser_timeout = chaser_timeout
        self.dt = DT
        self.rng = np.random.default_rng(seed)
        self.grid = g = MazeGrid(device)
        self.chaser_grid = cg = ChaserGrid(g)
        if not 1 <= k <= g.point_count:
            raise ValueError(f"points must be in [1, {g.point_count}]")
        self.t = torch.zeros(n, dtype=torch.long, device=device)
        self.started_close = torch.zeros_like(self.t, dtype=torch.bool)
        self.limit = torch.zeros_like(self.t)
        self.games = torch.arange(n, device=device)
        self.live = torch.zeros((n, g.point_count), dtype=torch.bool, device=device)
        self.runner = MazeRider(self, g, MODEL, checkpoint, seed, record)
        self.chaser = MazeRider(self, cg, CHASER_MODEL, checkpoint, seed + 100, record)
        self.riders = (self.runner, self.chaser)
        self.worlds = (self.runner.world, self.chaser.world)
        self.traces = [wp.to_torch(world.env.rider_trace) for world in self.worlds]
        self.steps = self.runner.world.cycle_steps * DECIMATION
        self.ticks = torch.arange(self.steps + 1, device=device)[:, None]
        self.runner.steps, self.runner.ticks = self.steps, self.ticks
        self.allowed = np.flatnonzero(cg.distance[:len(g.cells), cg.door].min(-1) >= 15 * g.cell)
        if self.close_starts:
            corridor = np.flatnonzero(np.array(g.cells)[:, 0] != TUNNEL_ROW)
            distances = cg.distance[:len(g.cells), corridor]
            self.close_candidates = [corridor[(row >= 10.) & (row <= 18.)] for row in distances]
            self.allowed_close = np.array([i for i in self.allowed if g.degree[i] > 1 and
                                           len(self.close_candidates[i])], dtype=int)
        step = g.first
        next_node = np.broadcast_to(np.arange(len(g.cells))[:, None], (len(g.cells), 5)).copy()
        for i, edges in enumerate(g.edges):
            for j, d in edges:
                next_node[i, d] = j
        self.next_point_step = g.tensor(next_node[np.arange(len(g.cells))[:, None], step[:, g.point_nodes]],
                                        torch.long)
        self.reset(torch.ones_like(self.t, dtype=torch.bool))

    def reset(self, mask):
        count = int(mask.sum())
        if not count:
            return
        g, cg, rng = self.grid, self.chaser_grid, self.rng
        xy, yaw, live, limit = g.episodes(rng, count, self.k, CYCLE_S)
        close = rng.random(count) < self.close_starts if self.close_starts else None
        if close is not None:
            nearby = np.empty(count, dtype=int)
            chaser_yaw = np.empty(count, dtype=np.float32)
        if not self.solo:
            # Preserve the point sampler's mixture, then choose an eligible start for that set.
            for i, points in enumerate(live):
                remaining = np.flatnonzero(points)
                is_close = close is not None and close[i]
                candidates = self.allowed_close if is_close else self.allowed
                allowed = candidates[~np.isin(candidates, g.point_nodes[remaining])]
                if not len(allowed):
                    raise ValueError("No eligible runner start for the sampled live points")
                start = rng.choice(allowed)
                xy[i], yaw[i] = g.centres[start], g.headings[start, rng.integers(g.degree[start])]
                if is_close:
                    chaser = nearby[i] = rng.choice(self.close_candidates[start])
                    chaser_yaw[i] = cg.first[chaser, start] * np.pi / 2
                    facing = g.first[start, chaser] * np.pi / 2
                    headings = g.headings[start, :g.degree[start]]
                    yaw[i] = facing if rng.random() < .5 else rng.choice(headings[~np.isclose(headings, facing)])
                here, length = start, 0.
                while len(remaining):
                    nearest = g.point_distance[here, remaining].argmin()
                    length += g.point_distance[here, remaining[nearest]]
                    here = g.point_nodes[remaining[nearest]]
                    remaining = np.delete(remaining, nearest)
                limit[i] = np.ceil(1.5 * float(length) / (.6 * CYCLE_S)) + 10
        self.runner.reset(mask, g.tensor(np.column_stack((xy, yaw))))
        box = rng.choice(cg.box, size=count) if not self.solo else np.full(count, cg.box[len(cg.box) // 2])
        chaser_xy, headings = cg.centres[box], cg.headings[box, rng.integers(cg.degree[box])]
        if close is not None:
            chaser_xy[close], headings[close] = cg.centres[nearby[close]], chaser_yaw[close]
            self.started_close[mask] = g.tensor(close, torch.bool)
        self.chaser.reset(mask, cg.tensor(np.column_stack((chaser_xy, headings))), noisy=not self.solo)
        self.live[mask] = g.tensor(live, torch.bool)
        self.limit[mask] = g.tensor(limit, torch.long)
        self.t[mask] = 0

    def targets(self, runner_xy, chaser_xy):
        g, cg = self.grid, self.chaser_grid
        _, runner, _ = g.rider_cells(runner_xy)
        _, runner_chase, _ = cg.rider_cells(runner_xy)
        _, chaser, _ = cg.rider_cells(chaser_xy)
        distances = self.runner.point_distances(runner)
        nearest = distances.argmin(-1)
        nearest_distance = distances.gather(1, nearest[:, None]).squeeze(-1)
        ahead = runner
        for _ in range(4):
            ahead = self.next_point_step[ahead, nearest]
        distance = cg.bfs[chaser, runner_chase]
        intercept = torch.where((distance <= 6.) | ~nearest_distance.isfinite(), runner_chase, ahead)
        return runner_chase, chaser, intercept, nearest, nearest_distance

    def guide(self, *, pursuit=False):
        g = self.chaser_grid
        runner, chaser = (rider.world.pose() for rider in self.riders)
        runner_node, chaser_node, target, _, _ = self.targets(runner[:, :2], chaser[:, :2])
        if pursuit:
            target = runner_node
        direction = g.directions[chaser_node, target]
        # Convert the one-cell hop to a physical centre on the other side of the seam if necessary.
        aim = g.centres_t[chaser_node] + g.vectors[direction] * g.cell
        delta = rider_delta(g, chaser[:, :2], aim)
        err = wrap(torch.atan2(delta[:, 1], delta[:, 0]) - chaser[:, 2])
        speed = .8 * (1 - err.abs() / 1.2).clamp(0., 1.).pow(1.5)
        lo, hi = SPEED_RANGE
        unit = torch.stack((2 * (speed - lo) / (hi - lo) - 1, err / TURN_LIMIT), -1)
        return unit.clamp(-.999, .999).atanh()

    def obs(self, *, runner_only=False):
        g = self.chaser_grid
        runner, chaser = (torch.nan_to_num(r.world.pose(), nan=0., posinf=0., neginf=0.) for r in self.riders)
        rxy, cxy, ryaw, cyaw = runner[:, :2], chaser[:, :2], runner[:, 2], chaser[:, 2]
        rn, cn, target, nearest, nearest_distance = self.targets(rxy, cxy)

        def direction(source, dest, yaw):
            return local_velocity(g.vectors[g.directions[source, dest]], yaw)

        def relative(source, dest, yaw, velocity):
            return ((local_velocity(rider_delta(g, source, dest), yaw) / 20.).clamp(-1, 1),
                    local_velocity(velocity, yaw) / SPEED_RANGE[1])

        distance = g.bfs[cn, rn, None] / 50.
        flags = (self.runner.teleported[:, None], self.chaser.teleported[:, None])
        inside = g.nodes_at(g.rc(cxy)) == cn
        runner_extra = torch.cat((*relative(rxy, cxy, ryaw, self.chaser.velocity), distance,
                                  direction(rn, cn, ryaw), (g.in_box[cn] & inside)[:, None], *flags), -1)
        runner_obs = torch.cat((self.runner.obs(runner),
                                torch.nan_to_num(runner_extra, nan=0., posinf=0., neginf=0.)), -1)
        if runner_only:
            return runner_obs

        crc, _, offset = g.rider_cells(cxy)
        delta = rider_delta(g, cxy[:, None], g.point_xy_t[None])
        angle = torch.atan2(delta[..., 1], delta[..., 0]) - cyaw[:, None]
        sector = ((angle + torch.pi / 8) / (torch.pi / 4)).floor().long().remainder(8)
        sectors = cxy.new_zeros((self.n, 8))
        sectors.scatter_add_(1, sector, self.live.to(cxy.dtype) / self.k)
        point_delta = local_velocity(delta[self.games, nearest], cyaw) / 20.
        valid = nearest_distance.isfinite()
        own = torch.cat((
            self.chaser.history.div(self.chaser.command_scale).flatten(1),
            self.chaser.measured / self.chaser.command_scale, cyaw.sin()[:, None], cyaw.cos()[:, None],
            offset / (g.cell / 2), g.window_obs(crc, self.live), g.rays(cxy, cyaw)), -1).clamp(-1, 1)
        chaser_obs = torch.cat((own,
            *relative(cxy, rxy, cyaw, self.runner.velocity), self.runner.measured[:, 1:2] / TURN_LIMIT,
            distance, direction(cn, rn, cyaw), direction(cn, target, cyaw), g.bfs[cn, target, None] / 50.,
            point_delta.masked_fill(~valid[:, None], 0), nearest_distance.masked_fill(~valid, 0)[:, None] / 50.,
            sectors, self.live.sum(-1, keepdim=True) / self.k, (1 - self.t / self.limit)[:, None], *flags), -1)
        return runner_obs, torch.nan_to_num(chaser_obs, nan=0., posinf=0., neginf=0.)

    def pursuit_potential(self, runner, chaser):
        g = self.chaser_grid
        _, r, _ = g.rider_cells(runner)
        _, c, _ = g.rider_cells(chaser)
        return -g.bfs[c, r].clamp_max(40.)

    def advance(self, commands, capture):
        if not self.solo:
            return RunnerGame.advance(self, commands, capture)
        samples = []

        def record(extra):
            trace = self.traces[RUNNER]
            sample = trace.clone()
            sample[-1, :, 4] = torch.where(extra["fall_cause"] == 6, 6., sample[-1, :, 4])
            samples.append(sample)
            if capture:
                capture(None)

        _, pose, motion = self.runner.world.cycle(commands[RUNNER], on_policy_step=record)
        parked = self.chaser.world.pose()
        still = torch.zeros_like(motion)
        boundary = torch.cat((pose[:, :2], motion[:, :2], torch.zeros_like(motion[:, :1])), -1)
        parked_trace = torch.cat((parked[:, :2], still), -1).expand(self.steps + 1, -1, -1)
        return (pose, parked), (motion, still), (torch.cat((*samples, boundary[None])), parked_trace)

    @torch.no_grad()
    def step(self, actions, *, recording=False):
        before = [r.world.pose() for r in self.riders]
        phi0 = torch.stack((self.runner.potential(before[RUNNER][:, :2]),
                            self.pursuit_potential(before[RUNNER][:, :2], before[CHASER][:, :2])))
        commands = [command_from(raw, rider.history[:, 0], 0.)[0] for raw, rider in zip(actions, self.riders)]
        for rider in self.riders:
            rider.wraps.zero_()
        poses = [[], []]

        def capture(_):
            poses[RUNNER].append(self.runner.qpos_trace.clone())
            if not self.solo:
                poses[CHASER].append(self.chaser.qpos_trace.clone())

        after, _, trace = self.advance(commands, capture if recording else None)
        hit = self.runner.collections(trace[RUNNER], fall_ticks(trace[RUNNER]))
        completion = torch.where(self.live, hit, 0).amax(-1)
        outcome, end = first_event(self.grid, *trace, completion, solo=self.solo)
        collected = hit <= end[:, None]
        self.live &= ~collected
        self.t += 1
        outcome = torch.where((outcome == ONGOING) & (self.t >= self.limit), TIMEOUT, outcome)
        done = outcome != ONGOING
        at_end = [t[end, self.games] for t in trace]
        xy = [torch.where(s[:, :2].isfinite(), s[:, :2], p[:, :2]) for s, p in zip(at_end, before)]
        motion = torch.nan_to_num(torch.stack([s[:, 2:4] for s in at_end]), nan=0., posinf=0., neginf=0.)
        counts, scrapes = [], []
        for side, rider in enumerate(self.riders):
            path = trace[side][..., :2]
            jump = path[1:, :, 0] - path[:-1, :, 0]
            # The warp kernel only makes jumps of this size at a tunnel teleport.
            wraps = (jump.abs() > PORTAL_X) & (self.ticks[1:] <= end) & jump.isfinite()
            count = torch.where(end == self.steps, rider.wraps[:, 1], wraps.sum(0))
            counts.append(count)
            rider.teleported = count > 0
            scrapes.append(rider.grid.scrape(xy[side]))
            yaw = before[side][:, 2]
            delta = xy[side] - before[side][:, :2]
            delta[:, 0] -= rider.wraps[:, 0]
            speed = local_velocity(delta, yaw)[:, 0] / CYCLE_S
            turn = wrap(after[side][:, 2] - yaw) / CYCLE_S
            physical_end = done & (outcome != TIMEOUT)
            rider.measured = torch.where(physical_end[:, None], motion[side], torch.stack((speed, turn), -1))
            rider.measured = torch.nan_to_num(rider.measured, nan=0., posinf=0., neginf=0.)
            rider.history = torch.cat((commands[side][:, None], rider.history[:, :-1]), 1)
        phi1 = torch.stack((self.runner.potential(xy[RUNNER]), self.pursuit_potential(*xy)))
        scrapes, counts = torch.stack(scrapes), torch.stack(counts)
        parts = reward_parts(collected.sum(-1), self.live.sum(-1), outcome, phi0, phi1,
                             counts > 0, scrapes, motion, self.k, runner_fall_extra=self.runner_fall_extra,
                             runner_wall_cost=self.runner_wall_cost, runner_time_cost=self.runner_time_cost,
                             chaser_time_cost=self.chaser_time_cost, chaser_timeout=self.chaser_timeout)
        causes = torch.nan_to_num(torch.stack([s[:, 4] for s in at_end])).long()
        causes = torch.where(torch.stack([s[:, :2].isfinite().all(-1) for s in at_end]), causes, 6)
        info = dict(parts=parts, outcome=outcome, end_tick=end, duration=end * self.dt, wrap_counts=counts,
                    collected_at=hit.masked_fill(~collected, self.steps + 1), collected=collected.sum(-1),
                    scrape=scrapes, measured=torch.stack([r.measured for r in self.riders]), causes=causes)
        if recording:
            count = self.runner.qpos_trace.shape[1]
            poses[RUNNER] = torch.cat((*poses[RUNNER], self.runner.qpos[None, :count]))
            poses[CHASER] = (self.chaser.qpos[None, :count].expand(self.steps + 1, -1, -1) if self.solo
                             else torch.cat((*poses[CHASER], self.chaser.qpos[None, :count])))
            info["qpos"] = torch.stack(poses)
        return parts.sum(-1), done, info


class WidenedLinear(nn.Linear):
    def forward(self, obs):
        return self.forward_base(obs, self.weight)

    def forward_base(self, obs, weight):
        # Retain the original matmul shape so old outputs agree even when kernels
        # accumulate a wider dot product in a different order.
        base = nn.functional.linear(obs[..., :OBS_DIM].contiguous(), weight[:, :OBS_DIM].contiguous(),
                                    self.bias)
        return base + nn.functional.linear(obs[..., OBS_DIM:].contiguous(), weight[:, OBS_DIM:].contiguous())


def widen_runner(stage1):
    net = make_net(RUNNER)
    for wider, previous in ((net.actor, stage1.actor), (net.critic, stage1.critic)):
        for layer, old in zip(wider[1:], previous[1:]):
            layer.load_state_dict(old.state_dict())
        with torch.no_grad():
            wider[0].weight.zero_()
            wider[0].weight[:, :OBS_DIM].copy_(previous[0].weight)
            wider[0].bias.copy_(previous[0].bias)
    with torch.no_grad():
        net.log_std.copy_(stage1.log_std)
    return net.to(stage1.log_std.device)


def make_net(side):
    net = ActorCritic()
    dim = (RUNNER_DIM, CHASER_DIM)[side]
    linear = WidenedLinear if side == RUNNER else nn.Linear
    for model in (net.actor, net.critic):
        model[0] = linear(dim, model[0].out_features)
    with torch.no_grad():
        net.log_std.fill_(np.log(.3))
    return net


def newest_stage1():
    paths = []
    for path in (RUNS / "maze-bc3").glob("maze-*.pt"):
        if path.stem.split("-")[-1].isdigit():
            paths.append(path)
    if not paths:
        raise FileNotFoundError("No maze-bc3 checkpoint found; supply --runner-init")
    return max(paths, key=lambda path: int(path.stem.split("-")[-1]))


def add_game_args(parser):
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--runner-init", type=Path, help="stage-1 maze runner checkpoint (default: newest maze-bc3)")
    parser.add_argument("--points", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)


def save_policy(net, side, path, k, iteration):
    torch.save(dict(policy=f"maze_chase_{SIDES[side]}", obs_dim=net.actor[0].in_features,
                    actor=net.actor.state_dict(), critic=net.critic.state_dict(), log_std=net.log_std.detach(),
                    points=k, round=iteration), path)


def load_policy(path, side, device, *, saved=None):
    if saved is None:
        saved = torch.load(path, map_location=device, weights_only=True)
    if side == RUNNER and saved.get("policy") == "maze_runner":
        return load_nav(path, device)
    net = make_net(side).to(device)
    if saved.get("policy") != f"maze_chase_{SIDES[side]}" or saved.get("obs_dim") != net.actor[0].in_features:
        raise ValueError(f"{path} is not a compatible {SIDES[side]} checkpoint")
    net.actor.load_state_dict(saved["actor"])
    net.critic.load_state_dict(saved["critic"])
    with torch.no_grad():
        net.log_std.copy_(saved["log_std"])
    return net


class GameStats:
    """Complete-game statistics across rollout boundaries, plus per-cycle statistics."""
    def __init__(self, game):
        self.k = game.k
        self.totals = torch.zeros((game.n, 4), device=game.device)
        self.returns = torch.zeros((2, game.n, len(PARTS)), device=game.device)
        self.clear_round()

    def clear_round(self):
        device = self.totals.device
        self.outcomes = torch.zeros(len(OUTCOMES) - 1, device=device)
        self.finished = torch.zeros((len(OUTCOMES) - 1, 4), device=device)
        self.finished_returns = torch.zeros((2, len(PARTS)), device=device)
        self.outcome_returns = torch.zeros((len(OUTCOMES) - 1, 2, len(PARTS)), device=device)
        self.late_catches = torch.zeros(2, device=device)
        self.cycle_parts = torch.zeros_like(self.finished_returns)
        self.speed = torch.zeros(2, device=device)
        self.scrape = torch.zeros_like(self.speed)
        self.decisions = 0

    def clear_games(self):
        self.totals.zero_()
        self.returns.zero_()

    def add(self, info, done, active=None):
        self.decisions += len(done) if active is None else int(active.sum())
        if active is None:
            active = torch.ones_like(done)
        done = done & active
        values = torch.stack((info["collected"], info["duration"], *info["wrap_counts"]), -1)
        self.totals += values * active[:, None]
        self.returns += info["parts"] * active[None, :, None]
        self.cycle_parts += (info["parts"] * active[None, :, None]).sum(1)
        self.speed += (info["measured"][..., 0] * active).sum(-1)
        self.scrape += (info["scrape"] & active).sum(-1)
        ended = info["outcome"][:, None] == torch.arange(1, len(OUTCOMES), device=done.device)
        ended = (ended & done[:, None]).float()
        self.outcomes += ended.sum(0)
        self.finished += ended.T @ self.totals
        self.outcome_returns += (ended.T @ self.returns.transpose(0, 1).flatten(1)).reshape_as(self.outcome_returns)
        late_catch = (ended[:, CAUGHT - 1] > 0) & (self.totals[:, 0] == self.k - 1)
        self.late_catches += torch.stack((late_catch.sum(), (self.returns[RUNNER].sum(-1) * late_catch).sum()))

    def finish(self, done):
        self.totals.masked_fill_(done[:, None], 0.)
        self.finished_returns += (self.returns * done[None, :, None]).sum(1)
        self.returns.masked_fill_(done[None, :, None], 0.)

    def row(self):
        counts = self.outcomes.tolist()
        ended = int(sum(counts))
        records = self.finished.tolist()
        points, seconds, runner_wraps, chaser_wraps = self.finished.sum(0).tolist()
        caught = counts[CAUGHT - 1]
        late_count, late_return = self.late_catches.tolist()
        decisions = self.decisions

        def divide(value, n):
            return value / n if n else None

        def parts(values, count):
            return {side: {**{key: divide(value, count) for key, value in zip(PARTS, row)},
                           "total": divide(sum(row), count)}
                    for side, row in zip(SIDES, values.tolist())}

        return dict(games_ended=ended, outcome_shares={name: divide(count, ended)
                                                     for name, count in zip(OUTCOMES[1:], counts)},
                    outcome_counts={name: int(count) for name, count in zip(OUTCOMES[1:], counts)},
                    points_per_game=divide(points, ended), points_collected=int(points), time_s=seconds,
                    points_before_catch=divide(records[CAUGHT - 1][0], caught),
                    mean_catch_time=divide(records[CAUGHT - 1][1], caught),
                    mean_speed={side: divide(value, decisions) for side, value in zip(SIDES, self.speed.tolist())},
                    scrape_share={side: divide(value, decisions) for side, value in zip(SIDES, self.scrape.tolist())},
                    teleports_per_game=divide(runner_wraps + chaser_wraps, ended),
                    return_parts=parts(self.finished_returns, ended),
                    return_parts_by_outcome={name: parts(values, count) for name, values, count
                                             in zip(OUTCOMES[1:], self.outcome_returns, counts) if count},
                    runner_return_caught_after_k_minus_one=divide(late_return, late_count),
                    caught_after_k_minus_one=int(late_count),
                    reward_parts_per_cycle=parts(self.cycle_parts, decisions))
