"""Train a runner to collect a live subset of the maze points with the frozen walker."""
import argparse
from collections import deque
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from brake_nav import (ActorCritic, CYCLE_S, DEFAULT_CHECKPOINT, HISTORY, SPEED_RANGE,
                       TURN_LIMIT, WalkerWorld, advantages, command_from, mjw, run_path, wp, wrap)
from maze_grid import MODEL, PORTAL_X, TUNNEL_ROW, WINDOW, MazeGrid
from tools.maze_teacher import teacher_raw

GAMMA = .995
CURRICULUM = (10, 20, 40, 80, 160, 244)
OBS_DIM = 2 * HISTORY + 2 + 2 + 2 + 3 * WINDOW ** 2 + 16 + 4 * 4 + 8 + 2
REWARD_PARTS = ("points", "shaping", "time", "scrape", "completion", "fall")
STEP_RADIUS = .7
DEFAULT_LIMIT_SPEED = .6
DEFAULT_TIME_COST = .03
TEACHER_SETTINGS = dict(v_fast=.8, gain=1.)
DAGGER_BETAS = (1., .7, .4, .2, 0.)
BC_CAPACITY = 1_000_000


def reward_parts(collected, phi0, phi1, teleported, scrape, complete, cause, motion, k,
                 time_cost=DEFAULT_TIME_COST):
    v, w = motion.unbind(-1)
    fall_cost = 20. + 12. * v.square() + 40. * (v * w).abs()
    shaping = (.03 * (GAMMA * phi1 - phi0)).masked_fill((collected > 0) | teleported, 0.)
    return torch.stack((collected, shaping, torch.full_like(shaping, -time_cost), -.2 * scrape,
                        .5 * k * complete, -fall_cost * (cause != 0)), dim=-1)


def bootstrap(net, successor, complete, cause):
    return net.critic(successor).squeeze(-1).masked_fill(complete | (cause != 0), 0.)


class MazeGame:
    def __init__(self, n, device, checkpoint, seed, k, *, record=0,
                 limit_speed=DEFAULT_LIMIT_SPEED, time_cost=DEFAULT_TIME_COST):
        self.grid = g = MazeGrid(device)
        self.world = WalkerWorld(n, device, checkpoint, seed, model_path=MODEL, trace_physics=True,
                                 trace_qpos=record, tunnel=(PORTAL_X, g.tunnel_south, g.tunnel_north))
        from env import DECIMATION, DT

        self.dt = DT
        self.steps = self.world.cycle_steps * DECIMATION
        self.n, self.device, self.k = n, self.world.dev, k
        self.limit_speed, self.time_cost = limit_speed, time_cost
        self.rng = np.random.default_rng(seed)
        e = self.world.env
        self.base = e.base_qpos
        self.qpos = wp.to_torch(e.data.qpos)
        self.trace = wp.to_torch(e.rider_trace)
        self.qpos_trace = wp.to_torch(e.qpos_trace) if record else None
        self.wraps = wp.to_torch(e.tunnel_wraps)
        self.live = torch.zeros((n, g.point_count), dtype=torch.bool, device=device)
        self.history = torch.zeros((n, HISTORY, 2), device=device)
        self.measured = torch.zeros_like(self.history[:, 0])
        self.command_scale = g.tensor([SPEED_RANGE[1], TURN_LIMIT])
        self.t = torch.zeros(n, dtype=torch.long, device=device)
        self.limit = torch.zeros_like(self.t)
        self.games = torch.arange(n, device=device)
        self.ticks = torch.arange(self.steps + 1, device=device)[:, None]
        self.reset(torch.ones_like(self.t, dtype=torch.bool))

    def place(self, mask, xy_yaw, *, noisy=True):
        """Place rider centres at the specified XY and set the gait's heading target."""
        e = self.world.env
        q, v, speed = e.rig.reset_sample(e.generator, self.n, self.device, noisy=noisy, m3=True)
        q[mask, self.base:self.base + 2] = xy_yaw[:, :2]
        yaw = xy_yaw[:, 2]
        c, s = (yaw / 2).cos(), (yaw / 2).sin()
        w, x, y, z = q[mask, self.base + 3:self.base + 7].unbind(-1)
        q[mask, self.base + 3:self.base + 7] = torch.stack(
            (c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w), dim=-1)
        # Reset jitter in the forward direction, independent of corridor orientation.
        forward = v[mask, e.rig.base_dof]
        v[mask, e.rig.base_dof:e.rig.base_dof + 2] = torch.stack((forward * yaw.cos(), forward * yaw.sin()), -1)
        e.reset(mask, sample=(q, v, speed))
        e.target_heading[mask] = yaw
        with e.scope():
            mjw.forward(e.model, e.data)
            e.contacts()

    def reset(self, mask):
        count = int(mask.sum())
        if not count:
            return False
        g = self.grid
        xy, yaw, live, limit = g.episodes(self.rng, count, self.k, CYCLE_S,
                                            limit_speed=self.limit_speed)
        self.place(mask, g.tensor(np.column_stack((xy, yaw))))
        self.live[mask] = g.tensor(live, torch.bool)
        self.limit[mask] = g.tensor(limit, torch.long)
        self.t[mask] = 0
        self.history[mask] = 0.
        self.measured[mask] = self.world.motion()[mask, :2]
        return True

    def point_distances(self, nodes):
        return self.grid.distances_t[nodes].masked_fill(~self.live, torch.inf)

    def potential(self, xy):
        _, nodes, offset = self.grid.rider_cells(xy)
        nearest = self.point_distances(nodes).amin(-1)
        return -(nearest + offset.norm(dim=-1)).masked_fill(~self.live.any(-1), 0.)

    def point_candidates(self, nodes, forward):
        g = self.grid
        distances = self.point_distances(nodes)
        directions = g.first_t[nodes]
        # Use point index to break equal-distance ties deterministically.
        ranks = (distances / g.cell * g.point_count
                 + torch.arange(g.point_count, device=self.device))
        first = ranks.new_full((self.n, 5), torch.inf)
        first.scatter_reduce_(1, directions, ranks, reduce="amin", include_self=True)
        nearest = ranks == first.gather(1, directions)
        # A point in the rider's own cell has no first-step direction, but is always nearest.
        score = ranks - nearest * (g.distance.max() / g.cell + 1) * g.point_count
        indices = score.topk(4, largest=False, sorted=True).indices
        distances = distances.gather(1, indices)
        valid = distances.isfinite()
        vector = g.vectors[directions.gather(1, indices)]
        left = torch.stack((-forward[:, 1], forward[:, 0]), dim=-1)
        local = torch.stack(((vector * forward[:, None]).sum(-1), (vector * left[:, None]).sum(-1)), dim=-1)
        return torch.cat((distances.masked_fill(~valid, 0.)[..., None] / 50.,
                          local * valid[..., None], valid[..., None]), -1).flatten(1)

    def obs(self, pose=None):
        g = self.grid
        pose = self.world.pose() if pose is None else pose
        pose = torch.nan_to_num(pose, nan=0., posinf=0., neginf=0.)
        xy, heading = pose[:, :2], pose[:, 2]
        rc, nodes, offset = g.rider_cells(xy)
        heading_axes = torch.stack((heading.cos(), heading.sin()), -1)
        delta = g.point_xy_t[None] - xy[:, None]
        tunnel = ((rc[:, :1] == TUNNEL_ROW) & (g.rc(g.point_xy_t)[:, 0] == TUNNEL_ROW))
        dx = delta[..., 0]
        delta[..., 0] = torch.where(tunnel, (dx + PORTAL_X).remainder(2 * PORTAL_X) - PORTAL_X, dx)
        angle = torch.atan2(delta[..., 1], delta[..., 0])
        sector = ((angle + torch.pi / 8) / (torch.pi / 4)).floor().long().remainder(8)
        sectors = xy.new_zeros((self.n, 8))
        sectors.scatter_add_(1, sector, self.live.to(xy.dtype) / self.k)
        obs = torch.cat((self.history.div(self.command_scale).flatten(1), self.measured / self.command_scale,
                         heading_axes.flip(-1), offset / (g.cell / 2), g.window_obs(rc, self.live),
                         g.rays(xy, heading), self.point_candidates(nodes, heading_axes), sectors,
                         self.live.sum(-1, keepdim=True) / self.k, (1 - self.t / self.limit)[:, None]), -1)
        return torch.nan_to_num(obs).clamp(-1., 1.)

    def collections(self, trace, fall_tick):
        """A point within the radius must be the centre of the sampled cell."""
        g = self.grid
        xy = trace[..., :2]
        finite = xy.isfinite().all(-1)
        nodes = g.nodes_at(g.rc(xy), wrap_tunnel=False)
        ids = g.point_by_node[nodes.clamp_min(0)].masked_fill(nodes < 0, g.point_count)
        safe_ids = ids.clamp_max(g.point_count - 1)
        close = (xy - g.point_xy_t[safe_ids]).square().sum(-1) <= STEP_RADIUS ** 2
        hit = finite & (ids < g.point_count) & close & (self.ticks < fall_tick)
        first = torch.full_like(self.live, self.steps + 1, dtype=torch.long)
        first.scatter_reduce_(1, safe_ids.T, torch.where(hit, self.ticks, self.steps + 1).T, reduce="amin")
        return first.masked_fill(~self.live, self.steps + 1)

    @torch.no_grad()
    def step(self, raw, *, recording=False):
        cmd, _ = command_from(raw, self.history[:, 0], 0.)
        p0 = self.world.pose()
        phi0 = self.potential(p0[:, :2])
        samples, poses = [], []
        self.wraps.zero_()

        def capture(extra):
            sample = self.trace.clone()
            sample[-1, :, 4] = torch.where(extra["fall_cause"] == 6, 6., sample[-1, :, 4])
            samples.append(sample)
            if recording:
                poses.append(self.qpos_trace.clone())

        _, p1, motion = self.world.cycle(cmd, on_policy_step=capture)
        boundary = torch.cat((p1[:, :2], motion[:, :2], torch.zeros_like(motion[:, :1])), -1)
        trace = torch.cat((*samples, boundary[None]))
        valid_xy = trace[..., :2].isfinite().all(-1)
        causes = trace[..., 4].long().masked_fill(~valid_xy, 6)
        fall_tick = torch.where(causes > 0, self.ticks, self.steps + 1).amin(0)
        collected_at = self.collections(trace, fall_tick)
        collected = collected_at <= self.steps
        self.live &= ~collected
        complete = ~self.live.any(-1)
        end_tick = torch.where(complete, collected_at.masked_fill(~collected, 0).amax(-1), fall_tick)
        end_tick = end_tick.clamp_max(self.steps)
        cause = causes[end_tick, self.games].masked_fill(complete, 0)
        at_end = trace[end_tick, self.games]
        end_xy = torch.where(at_end[:, :2].isfinite(), at_end[:, :2], p0[:, :2])
        self.t += 1
        truncated = (self.t >= self.limit) & ~complete & (cause == 0)
        done = complete | (cause != 0) | truncated

        shift, wraps = self.wraps.unbind(-1)
        teleported = wraps > 0
        # For terminal events use the recorded instantaneous motion. For ongoing cycles
        # measure forward displacement and heading change across the full wrapped cycle.
        duration = end_tick * self.dt
        delta = end_xy - p0[:, :2]
        delta[:, 0] -= shift
        forward = torch.stack((p0[:, 2].cos(), p0[:, 2].sin()), dim=-1)
        speed = (delta * forward).sum(-1) / CYCLE_S
        turn = wrap(p1[:, 2] - p0[:, 2]) / CYCLE_S
        v_w = torch.nan_to_num(at_end[:, 2:4], nan=0., posinf=0., neginf=0.)
        terminal = complete | (cause != 0)
        self.measured = torch.where(terminal[:, None], v_w, torch.stack((speed, turn), -1))
        self.history = torch.cat((cmd[:, None], self.history[:, :-1]), dim=1)
        scrape = self.grid.scrape(end_xy)
        parts = reward_parts(collected.sum(-1), phi0, self.potential(end_xy), teleported, scrape,
                             complete, cause, v_w, self.k, self.time_cost)
        info = dict(complete=complete, cause=cause, truncated=truncated, parts=parts, scrape=scrape,
                    duration=duration, cmd=cmd, measured=self.measured, teleported=teleported,
                    end_xy=end_xy, collected_at=collected_at, end_tick=end_tick)
        if recording:
            info["qpos"] = torch.cat((*poses, self.qpos[None, :self.qpos_trace.shape[1]]))
            info["motion"] = trace[:, :self.qpos_trace.shape[1], 2:4]
        return parts.sum(-1), done, info


def load_nav(path, device):
    net = ActorCritic()
    for model in (net.actor, net.critic):
        model[0] = nn.Linear(OBS_DIM, model[0].out_features)
    net.to(device)
    if path is not None:
        saved = torch.load(path, weights_only=True, map_location=device)
        if saved.get("policy") != "maze_runner" or saved.get("obs_dim") != OBS_DIM:
            raise ValueError(f"{path} is not a compatible maze checkpoint")
        net.actor.load_state_dict(saved["actor"])
        net.critic.load_state_dict(saved["critic"])
        with torch.no_grad():
            net.log_std.copy_(saved["log_std"])
    return net


def keep_dagger_labels(scrapes, falls, episode_steps):
    """Keep labels outside scrape cycles and the last six decisions of a fall."""
    keep = ~scrapes & ~falls
    for offset in range(1, min(5, len(keep) - 1) + 1):
        keep[:-offset] &= ~(falls[offset:] & (episode_steps[offset:] >= offset))
    return keep


@torch.no_grad()
def dagger_rollout(game, net, cycles, beta):
    observations, labels, scrapes, falls, episode_steps, stats = [], [], [], [], [], []
    for _ in range(cycles):
        obs = game.obs()
        teacher = teacher_raw(game, **TEACHER_SETTINGS)
        student = torch.rand(game.n, device=game.device) >= beta
        raw = torch.where(student[:, None], net.actor(obs), teacher)
        episode_steps.append(game.t.clone())
        _, done, info = game.step(raw)
        fallen = info["cause"] != 0
        observations.append(obs)
        labels.append(teacher.clamp(-2.5, 2.5))
        scrapes.append(info["scrape"])
        falls.append(fallen)
        stats.append(torch.stack((student.sum(), (student & done).sum(), (student & fallen).sum(),
                                  (student & info["complete"]).sum(),
                                  (student * info["parts"][:, 0]).sum(),
                                  (student * info["duration"]).sum())))
        game.reset(done)

    keep = keep_dagger_labels(*map(torch.stack, (scrapes, falls, episode_steps)))
    rows = torch.cat((torch.stack(observations)[keep], torch.stack(labels)[keep]), dim=-1)
    decisions, ended, fallen, complete, points, seconds = torch.stack(stats).sum(0).tolist()
    metrics = dict(rows_kept=len(rows), rows_dropped=keep.numel() - len(rows),
                   student_decisions=int(decisions), student_episodes=int(ended),
                   student_falls=int(fallen), student_completions=int(complete),
                   student_points=int(points), student_time_s=seconds,
                   student_fall_rate=fallen / ended if ended else None,
                   student_completion_rate=complete / ended if ended else None,
                   student_points_per_minute=60 * points / seconds if seconds else None)
    return rows, metrics


def imitate(game, net, rounds, cycles, write_row):
    opt = torch.optim.Adam(net.actor.parameters(), lr=1e-3)
    dataset = game.history.new_empty((0, OBS_DIM + 2))
    for index in range(rounds):
        # Each round starts fresh so no fall window crosses a change of policy.
        if index:
            game.reset(torch.ones_like(game.t, dtype=torch.bool))
        beta = DAGGER_BETAS[min(index, len(DAGGER_BETAS) - 1)]
        rows, metrics = dagger_rollout(game, net, 3 * cycles, beta)
        rows = rows[-BC_CAPACITY:]
        previous = dataset[max(0, len(dataset) + len(rows) - BC_CAPACITY):]
        evicted = len(dataset) - len(previous) + metrics["rows_kept"] - len(rows)
        dataset = torch.cat((previous, rows))
        del previous, rows
        bc_loss = None
        if len(dataset):
            for _ in range(4):
                total_loss = dataset.new_zeros(())
                for idx in torch.randperm(len(dataset), device=game.device).split(4096):
                    obs, label = dataset[idx].split((OBS_DIM, 2), dim=-1)
                    loss = F.mse_loss(net.actor(obs).tanh(), label.tanh())
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    total_loss += loss.detach() * len(idx)
            bc_loss = total_loss.item() / len(dataset)
        # Terminal rates count games ending on student decisions during the mixed rollout.
        write_row(dict(stage="imitation", round=index + 1, beta=beta, bc_loss=bc_loss,
                       dataset_rows=len(dataset), rows_evicted=evicted, **metrics))


def bc_weight(iteration):
    return float(np.interp(iteration, (1, 25, 75, 115), (1., .7, .2, 0.)))


@torch.no_grad()
def policy_metrics(net, obs, raw, logp, labels, returns, clip):
    dist = net.dist(obs)
    log_ratio = dist.log_prob(raw).sum(-1) - logp
    variance = returns.var(unbiased=False).item()
    residual = returns - net.critic(obs).squeeze(-1)
    return dict(kl=(log_ratio.expm1() - log_ratio).mean().item(),
                clip_fraction=(log_ratio.expm1().abs() > clip).float().mean().item(),
                explained_variance=1 - residual.var(unbiased=False).item() / variance if variance else None,
                bc_mse=F.mse_loss(dist.mean.tanh(), labels).item())


def update_maze(net, opt, transitions, teacher_labels, ppo_iteration):
    from runner_nav import ppo_update

    obs, raw, logp, values, next_values, dones, rewards = map(torch.stack, zip(*transitions))
    adv = advantages(rewards, values, next_values, dones, GAMMA)
    returns = (adv + values).flatten()
    adv = adv.flatten()
    obs, raw, logp = (item.flatten(0, 1) for item in (obs, raw, logp))
    labels = torch.stack(teacher_labels).flatten(0, 1).tanh()
    clip = .1 if ppo_iteration <= 20 else .2
    beta = bc_weight(ppo_iteration)
    if ppo_iteration <= 0:
        ppo_update(net, opt, transitions, GAMMA, warm=True, grad_clip=.5)
        metrics = policy_metrics(net, obs, raw, logp, labels, returns, clip)
        return dict(beta_bc=0., ppo_clip=clip, update_epochs=5, **metrics)

    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    for epoch in range(1, 6):
        for idx in torch.randperm(len(adv), device=obs.device).chunk(4):
            dist = net.dist(obs[idx])
            ratio = (dist.log_prob(raw[idx]).sum(-1) - logp[idx]).exp()
            policy_loss = -torch.minimum(ratio * adv[idx], ratio.clamp(1 - clip, 1 + clip) * adv[idx]).mean()
            value_loss = .5 * (net.critic(obs[idx]).squeeze(-1) - returns[idx]).square().mean()
            bc_loss = F.mse_loss(dist.mean.tanh(), labels[idx])
            loss = policy_loss + value_loss + beta * bc_loss - .002 * dist.entropy().sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), .5, error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                net.log_std.clamp_(-2., -.5)
        metrics = policy_metrics(net, obs, raw, logp, labels, returns, clip)
        if metrics["kl"] > .03:
            break
    return dict(beta_bc=beta, ppo_clip=clip, update_epochs=epoch, **metrics)


def train(args):
    torch.manual_seed(args.seed)
    levels = iter(CURRICULUM if args.points == "auto" else (args.points,))
    if args.points == "auto":
        levels = iter([k for k in CURRICULUM if k >= args.start_k])
    game = MazeGame(args.envs, args.device, args.checkpoint, args.seed, next(levels),
                    limit_speed=args.limit_speed, time_cost=args.time_cost)

    net = load_nav(args.init, args.device)
    with torch.no_grad():
        if not args.resume_iter:
            net.log_std.fill_(math.log(.3))
    # The critic gets its own, faster learning rate: at the actor's 1e-4 it never fit the fall-dominated returns
    # (explained variance stayed at 0.0 for 37 iterations).
    opt = torch.optim.Adam([dict(params=list(net.actor.parameters()) + [net.log_std], lr=args.lr),
                            dict(params=net.critic.parameters(), lr=args.critic_lr)])
    out = run_path(args.name)
    out.mkdir(parents=True, exist_ok=True)
    window = deque(maxlen=20)
    episode_points = torch.zeros_like(game.t)
    episode_time = game.grid.tensor(np.zeros(game.n))

    def save(path, k):
        torch.save(dict(actor=net.actor.state_dict(), critic=net.critic.state_dict(),
                        log_std=net.log_std.detach().cpu(), obs_dim=OBS_DIM, points=k,
                        policy="maze_runner"), path)

    with (out / "log.jsonl").open("w") as log:
        def write_row(row):
            line = json.dumps(dict(limit_speed=args.limit_speed, time_cost=args.time_cost, **row),
                              allow_nan=False)
            log.write(line + "\n")
            log.flush()
            print(line, flush=True)

        if args.imitate:
            imitate(game, net, args.imitate, args.cycles, write_row)
            save(out / "imitation.pt", game.k)
            game.reset(torch.ones_like(game.t, dtype=torch.bool))
        obs = game.obs()
        for iteration in range(1, args.iters + 1):
            started = time.perf_counter()
            k = game.k
            transitions, labels, stats, ended_stats = [], [], [], []
            for _ in range(args.cycles):
                with torch.no_grad():
                    dist = net.dist(obs)
                    raw = dist.sample()
                    logp = dist.log_prob(raw).sum(-1)
                    value = net.critic(obs).squeeze(-1)
                    labels.append(teacher_raw(game, **TEACHER_SETTINGS))
                    reward, done, info = game.step(raw)
                    successor = game.obs()
                    next_value = bootstrap(net, successor, info["complete"], info["cause"])
                    transitions.append((obs, raw, logp, value, next_value, done, reward))
                    episode_points += info["parts"][:, 0].long()
                    episode_time += info["duration"]
                    ended_stats.append(torch.stack((done.sum(), info["complete"].sum(), (info["cause"] != 0).sum(),
                                                    info["truncated"].sum(), (episode_points * done).sum(),
                                                    (episode_time * done).sum())))
                    episode_points.masked_fill_(done, 0)
                    episode_time.masked_fill_(done, 0.)
                    stats.append(torch.cat((info["parts"], info["scrape"][:, None], info["measured"][:, :1]), -1))
                    obs = game.obs() if game.reset(done) else successor
            warm = iteration <= args.critic_warmup
            metrics = update_maze(net, opt, transitions, labels, iteration - args.critic_warmup + args.resume_iter)
            ended, complete, falls, truncs, points, seconds = torch.stack(ended_stats).sum(0).tolist()
            means = torch.cat(stats).mean(0).tolist()
            row = dict(stage="critic_warmup" if warm else "ppo", iter=iteration, K=k, episodes=int(ended),
                       completion_rate=complete / ended if ended else None,
                       fall_rate=falls / ended if ended else None,
                       truncation_rate=truncs / ended if ended else None,
                       points_per_game=points / ended if ended else None,
                       points_per_minute=60 * points / seconds if seconds else None,
                       scrape_share=means[-2], mean_speed=means[-1],
                       reward_parts=dict(zip(REWARD_PARTS, means)), std=net.log_std.exp().tolist(),
                       critic_warmup=warm, iteration_s=time.perf_counter() - started, **metrics)
            write_row(row)
            if iteration % 25 == 0:
                save(out / f"maze-{iteration}.pt", k)
            window.append((ended, complete, falls))
            total, wins, failed = map(sum, zip(*window))
            if (args.points == "auto" and iteration < args.iters and len(window) == 20 and total
                    and wins / total >= .7 and failed / total <= args.promote_falls):
                next_k = next(levels, None)
                if next_k is not None:
                    game.k = next_k
                    game.reset(torch.ones_like(game.t, dtype=torch.bool))
                    obs = game.obs()
                    episode_points.zero_()
                    episode_time.zero_()
                    window.clear()
    save(out / "maze.pt", game.k)


def points_arg(value):
    if value == "auto":
        return value
    try:
        count = int(value)
        if 1 <= count <= CURRICULUM[-1]:
            return count
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("expected auto or an integer in [1, 244]")


def add_world_args(parser):
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--points", type=points_arg, default="auto")
    parser.add_argument("--limit-speed", type=lambda value: nonnegative_float(value, positive=True),
                        default=DEFAULT_LIMIT_SPEED, help="assumed speed in m/s for the episode time limit")


def nonnegative_float(value, *, positive=False):
    number = float(value)
    if not math.isfinite(number) or number < 0 or (positive and number == 0):
        raise argparse.ArgumentTypeError("expected a finite, " + ("positive" if positive else "nonnegative") + " number")
    return number


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_world_args(parser)
    parser.add_argument("--init", type=lambda value: None if value == "none" else Path(value), default=None)
    parser.add_argument("--iters", type=int, default=150)
    parser.add_argument("--envs", type=int, default=2048)
    parser.add_argument("--cycles", type=int, default=16)
    parser.add_argument("--name", default="maze-nav")
    parser.add_argument("--critic-lr", type=float, default=1e-3)
    parser.add_argument("--critic-warmup", type=int, help="critic-only iterations (default 10 with imitation, otherwise 5)")
    parser.add_argument("--imitate", type=int, default=0, help="number of DAgger rounds before PPO")
    parser.add_argument("--time-cost", type=nonnegative_float, default=DEFAULT_TIME_COST)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--start-k", type=int, default=CURRICULUM[0], help="first live-point level with --points auto")
    parser.add_argument("--promote-falls", type=float, default=.03, help="max training fall share over 20 rounds to move up a level")
    parser.add_argument("--resume-iter", type=int, default=0, help="PPO round the --init snapshot reached (skips BC and small clip)")
    args = parser.parse_args()
    if args.critic_warmup is None:
        args.critic_warmup = 10 if args.imitate else 5
    if min(args.iters, args.envs, args.cycles) < 1 or min(args.critic_warmup, args.imitate) < 0:
        parser.error("iters, envs, and cycles must be positive; critic-warmup and imitate must be nonnegative")
    train(args)
