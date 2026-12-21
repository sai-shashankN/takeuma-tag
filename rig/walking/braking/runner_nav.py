"""Train a runner navigator against frozen chasers on two independent walkers."""
import argparse
import json
import math
from pathlib import Path
import time

import torch
from torch import nn
import warp as wp

from brake_nav import (
    ActorCritic, CYCLE_S, DEFAULT_CATCH_RADIUS, DEFAULT_CHECKPOINT, EPISODE_CYCLES,
    HISTORY, RUNNER_TURN, RUNS, SPEED_RANGE, TURN_LIMIT, WalkerWorld, advantages,
    chaser_observation, command_from, load_nav, local_velocity, mjw, run_path, wall_rays, wrap,
)
from env import DECIMATION, DT, RANDOM_HEADING

FINAL_CHASER = RUNS / "chaser-final.pt"
HELDOUT_CHASER = RUNS / "brake-endless-r04/navigator-1000.pt"
CHASER_POOL = (RUNS / "brake-endless-v2/navigator-1000.pt",
               RUNS / "brake-endless-v2/navigator-1500.pt", FINAL_CHASER)
OBS_DIM = HISTORY * 4 + 4 + 3 + 6 + 1 + 1
ONGOING, CAUGHT, RUNNER_FELL, CHASER_FELL, ESCAPED = range(5)
OUTCOMES = ("ongoing", "caught", "runner_fell", "chaser_fell", "escaped")
REWARD_PARTS = ("alive", "distance", "action_change", "caught", "escaped", "runner_fell", "chaser_fell")


def random_starts(n, half, rand):
    """Return two positions with uniform separation, direction and feasible midpoint."""
    separation = 2. + 8. * rand(n)
    angle = 2. * math.pi * rand(n)
    offset = 0.5 * separation[:, None] * torch.stack([angle.cos(), angle.sin()], dim=-1)
    room = half - 2. - offset.abs()
    midpoint = (2. * rand(n, 2) - 1.) * room
    return midpoint - offset, midpoint + offset, separation


def place(world, mask, xy):
    """Reset the walker and translate its randomized mounted pose to the start."""
    e, r = world.env, world.env.rig
    e.reset(mask)
    with e.scope():
        q = wp.to_torch(e.data.qpos)
        base = r.model.joint("rider_base").qposadr[0]
        q[mask, base:base + 2] = xy
        mjw.kinematics(e.model, e.data)
        mjw.forward(e.model, e.data)


def first_event(distance, runner_cause, chaser_cause):
    """Find the first event per game, with catch priority on ties.

    If both walkers fall on the same step, charge the runner's own fall.
    For live games, return the last sample as their end-of-cycle state.
    """
    event = torch.where(chaser_cause != 0, CHASER_FELL, ONGOING)
    event = torch.where(runner_cause != 0, RUNNER_FELL, event)
    event = torch.where(distance < DEFAULT_CATCH_RADIUS, CAUGHT, event)
    ticks = torch.arange(len(distance), device=distance.device)[:, None]
    first = torch.where(event != ONGOING, ticks, len(distance)).amin(dim=0)
    step = first.clamp_max(len(distance) - 1)
    outcome = event.gather(0, step[None]).squeeze(0)
    return outcome, step


class RiderHistory:
    def __init__(self, n, device):
        self.meas = torch.zeros(n, 2, device=device)
        self.cmd = torch.zeros_like(self.meas)
        self.unit = torch.zeros_like(self.meas)
        self.own = torch.zeros(n, HISTORY, 4, device=device)
        self.velocity = torch.zeros(n, 3, 2, device=device)
        self.turn = torch.zeros(n, device=device)
        self.tilt = torch.zeros_like(self.turn)
        self.tilt_change = torch.zeros_like(self.turn)

    def reset(self, mask, tilt):
        self.meas[mask] = self.cmd[mask] = self.unit[mask] = 0.
        self.own[mask] = self.velocity[mask] = self.turn[mask] = self.tilt_change[mask] = 0.
        self.tilt[mask] = tilt[mask]

    def update(self, before, after, cmd, unit, tilt):
        displacement = after[:, :2] - before[:, :2]
        heading = before[:, 2]
        speed = (displacement[:, 0] * heading.cos() + displacement[:, 1] * heading.sin()) / CYCLE_S
        delta = wrap(after[:, 2] - heading)
        self.meas = torch.stack([speed, delta / CYCLE_S], dim=-1)
        normalized = torch.cat([self.meas, cmd - self.meas], dim=-1)
        normalized[:, (0, 2)] /= SPEED_RANGE[1]
        normalized[:, (1, 3)] /= TURN_LIMIT
        self.own = torch.cat([normalized[:, None], self.own[:, :-1]], dim=1)
        self.velocity = torch.cat([displacement[:, None] / CYCLE_S, self.velocity[:, :2]], dim=1)
        self.turn = (delta / (RUNNER_TURN * CYCLE_S)).clamp(-3., 3.)
        self.cmd, self.unit = cmd, unit
        self.tilt_change, self.tilt = tilt - self.tilt, tilt


class FrozenChasers:
    def __init__(self, paths, device, sample_probability):
        self.policies = [load_nav(path, device).eval().requires_grad_(False) for path in paths]
        self.scales = [torch.load(path, weights_only=True, map_location="cpu").get("limit_scale", 1.)
                       for path in paths]
        self.actor_uses_tilt = any(net.tilt_obs == "both" for net in self.policies)
        self.sample_probability = sample_probability

    def act(self, obs, history, pick, sample, gen):
        # Batch each actor over the same worlds to avoid device synchronization on dynamic slices.
        noise = None
        if self.sample_probability > 0.:
            noise = torch.randn(history.cmd.shape, device=obs.device, generator=gen)
        cmd, unit = torch.zeros_like(history.cmd), torch.zeros_like(history.unit)
        for i, (net, scale) in enumerate(zip(self.policies, self.scales)):
            raw = net.actor(obs[:, :net.actor_dim])
            if noise is not None:
                raw = torch.where(sample[:, None], raw + noise * net.log_std.exp(), raw)
            policy_cmd, policy_unit = command_from(raw, history.cmd, scale)
            selected = pick[:, None] == i
            cmd = torch.where(selected, policy_cmd, cmd)
            unit = torch.where(selected, policy_unit, unit)
        return cmd, unit


class RunnerGame:
    """Both commands are chosen from the same state, then both walkers advance."""
    def __init__(self, n, device, checkpoint, seed, chasers):
        if not RANDOM_HEADING:
            raise ValueError("Runner games require RANDOM_HEADING=1 for independent randomized starts")
        self.chaser = WalkerWorld(n, device, checkpoint, seed, trace_physics=True)
        self.runner = WalkerWorld(n, device, checkpoint, seed + 100, trace_physics=True)
        self.worlds = (self.chaser, self.runner)
        self.n, self.dev, self.half = n, self.runner.dev, self.runner.arena_half
        self.gen = torch.Generator(device=self.dev).manual_seed(seed + 200)
        self.chasers = chasers
        self.rh, self.ch = (RiderHistory(n, self.dev) for _ in self.worlds)
        self.t = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.pick = torch.zeros_like(self.t)
        self.sample = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.separation = torch.zeros(n, device=self.dev)
        self.start = torch.zeros(n, 2, 3, device=self.dev)
        self.traces = [wp.to_torch(w.env.rider_trace) for w in self.worlds]
        self.reset(torch.ones_like(self.sample))

    def rand(self, *shape):
        return torch.rand(*shape, device=self.dev, generator=self.gen)

    def reset(self, mask):
        k = int(mask.sum())
        if not k:
            return
        chaser_xy, runner_xy, separation = random_starts(k, self.half, self.rand)
        place(self.chaser, mask, chaser_xy)
        place(self.runner, mask, runner_xy)
        self.start[mask] = torch.stack([self.chaser.pose()[mask], self.runner.pose()[mask]], dim=1)
        self.ch.reset(mask, self.chaser.motion()[:, 2])
        self.rh.reset(mask, self.runner.motion()[:, 2])
        self.separation[mask] = separation
        self.t[mask] = 0
        if self.chasers is not None:
            self.pick[mask] = torch.randint(len(self.chasers.policies), (k,), device=self.dev, generator=self.gen)
            self.sample[mask] = self.rand(k) < self.chasers.sample_probability

    def chaser_obs(self, chaser, runner, *, include_tilt=False):
        ch, rh = self.ch, self.rh
        return chaser_observation(torch.cat([chaser, ch.meas], dim=-1), runner[:, :2],
                                  rh.velocity[:, 0], ch.unit, ch.own, self.half,
                                  rh.velocity[:, 1:], rh.turn,
                                  ch.tilt if include_tilt else None, ch.tilt_change)

    def obs(self):
        runner, chaser = self.runner.pose(), self.chaser.pose()
        delta = chaser[:, :2] - runner[:, :2]
        dist = (delta.norm(dim=-1) / 4.).clamp_max(3.)
        bearing = torch.atan2(delta[:, 1], delta[:, 0]) - runner[:, 2]
        geometry = torch.stack([dist, bearing.sin(), bearing.cos()], dim=-1)
        velocity = local_velocity(self.ch.velocity, runner[:, 2:3]).flatten(1) / 0.7
        walls = (wall_rays(runner, self.half) / 10.).clamp_max(1.5)
        time_left = (1. - self.t / EPISODE_CYCLES).clamp_min(0.)
        return torch.cat([self.rh.own.flatten(1), walls, geometry, velocity,
                          self.ch.turn[:, None], time_left[:, None]], dim=-1)

    def chaser_command(self, chaser, runner):
        if self.chasers is not None:
            obs = self.chaser_obs(chaser, runner, include_tilt=self.chasers.actor_uses_tilt)
            return self.chasers.act(obs, self.ch, self.pick, self.sample, self.gen)
        delta = runner[:, :2] - chaser[:, :2]
        bearing = wrap(torch.atan2(delta[:, 1], delta[:, 0]) - chaser[:, 2])
        speed = torch.full_like(bearing, 1.45)
        turn = (2. * bearing).clamp(-0.6, 0.6)
        return torch.stack([speed, turn], dim=-1), self.ch.unit

    def advance(self, commands, capture=None):
        obs, samples = [], [[], []]
        for world, cmd in zip(self.worlds, commands):
            world.env.command.copy_(cmd[:, 0])
            world.env.yaw_command.copy_(cmd[:, 1])
            obs.append(world.env.get_observations())
        for i in range(self.runner.cycle_steps):
            for j, world in enumerate(self.worlds):
                obs[j], _, _, extra = world.env.step(world.actor(obs[j]), auto_reset=False)
                trace = self.traces[j].clone()
                # ClockEnv reports numerical divergence separately from physical falls.
                trace[-1, :, 4] = torch.where(extra["fall_cause"] == 6, 6., trace[-1, :, 4])
                samples[j].append(trace)
            if capture is not None:
                capture((i + 1) * DECIMATION)
        poses = [w.pose() for w in self.worlds]
        motion = [w.motion() for w in self.worlds]
        traces = []
        for pose, meas, steps in zip(poses, motion, samples):
            # Cached substep samples are at interval starts. Include the final boundary too.
            boundary = torch.cat([pose[:, :2], meas[:, :2], torch.zeros_like(meas[:, :1])], dim=-1)
            traces.append(torch.cat([*steps, boundary[None]], dim=0))
        return poses, motion, traces

    @torch.no_grad()
    def step(self, raw, *, capture=None, diagnostics=False):
        chaser, runner = self.chaser.pose(), self.runner.pose()
        ch_cmd, ch_unit = self.chaser_command(chaser, runner)
        cmd, unit = command_from(raw, self.rh.cmd, 0.)
        (ch_end, r_end), (ch_motion, r_motion), (ch_trace, r_trace) = self.advance((ch_cmd, cmd), capture)
        distance = (r_trace[..., :2] - ch_trace[..., :2]).norm(dim=-1)
        distance = distance.masked_fill(~torch.isfinite(distance), math.inf)
        outcome, end_step = first_event(distance, r_trace[..., 4], ch_trace[..., 4])
        self.t += 1
        outcome = torch.where((outcome == ONGOING) & (self.t >= EPISODE_CYCLES), ESCAPED, outcome)
        games = torch.arange(self.n, device=self.dev)
        dist_start = distance[0]
        dist_end = distance[end_step, games]
        dist_end = torch.where(torch.isfinite(dist_end), dist_end, dist_start)
        at_end = r_trace[end_step, games]
        v, w = torch.nan_to_num(at_end[:, 2:4], nan=0., posinf=0., neginf=0.).unbind(dim=-1)
        fall_cost = 20. + 12. * v.square() + 40. * (v * w).abs()
        parts = torch.stack([torch.full_like(v, 0.1), 0.2 * (dist_end - dist_start),
                             -0.03 * (unit - self.rh.unit).square().sum(dim=-1),
                             -15. * (outcome == CAUGHT), 15. * (outcome == ESCAPED),
                             -fall_cost * (outcome == RUNNER_FELL), 2. * (outcome == CHASER_FELL)], dim=-1)
        # Terminal histories are masked out of PPO bootstrap and replaced at reset.
        ch_end = torch.where(torch.isfinite(ch_end), ch_end, chaser)
        r_end = torch.where(torch.isfinite(r_end), r_end, runner)
        self.ch.update(chaser, ch_end, ch_cmd, ch_unit, torch.nan_to_num(ch_motion[:, 2]))
        self.rh.update(runner, r_end, cmd, unit, torch.nan_to_num(r_motion[:, 2]))
        duration = end_step * DT
        info = dict(outcome=outcome, time_s=(self.t - 1) * CYCLE_S + duration, duration_s=duration,
                    end_step=end_step, parts=parts)
        if diagnostics:
            ticks = torch.arange(len(distance), device=self.dev)[:, None]
            xy = r_trace[..., :2]
            r_xy = torch.where(torch.isfinite(at_end[:, :2]), at_end[:, :2], runner[:, :2])
            ch_xy = ch_trace[end_step, games, :2]
            ch_xy = torch.where(torch.isfinite(ch_xy), ch_xy, chaser[:, :2])
            clearance = self.half - xy.abs()
            path_steps = (xy[1:] - xy[:-1]).norm(dim=-1)
            measured = (r_xy - runner[:, :2]) / duration.clamp_min(DT)[:, None]
            forward = torch.stack([runner[:, 2].cos(), runner[:, 2].sin()], dim=-1)
            info.update(v_cmd=cmd[:, 0], w_cmd=cmd[:, 1], v_meas=(measured * forward).sum(dim=-1),
                        chaser_v_cmd=ch_cmd[:, 0], chaser_w_cmd=ch_cmd[:, 1],
                        distance_start_m=dist_start, distance_end_m=dist_end,
                        min_distance_m=distance.masked_fill(ticks > end_step, math.inf).amin(dim=0),
                        path_m=path_steps.masked_fill((ticks[:-1] >= end_step) | ~torch.isfinite(path_steps),
                                                      0.).sum(dim=0),
                        near_wall_s=((clearance.amin(dim=-1) < 2.) & (ticks < end_step)).sum(dim=0) * DT,
                        corner_s=((clearance < 4.).all(dim=-1) & (ticks < end_step)).sum(dim=0) * DT,
                        circling_s=duration * ((cmd[:, 1].abs() > 0.5) & (cmd[:, 0] > 1.)),
                        runner_fall_cause=r_trace[end_step, games, 4].long(),
                        chaser_fall_cause=ch_trace[end_step, games, 4].long(),
                        v_at_end=v, w_at_end=w,
                        runner_x=r_xy[:, 0], runner_y=r_xy[:, 1], chaser_x=ch_xy[:, 0], chaser_y=ch_xy[:, 1])
        return parts.sum(dim=-1), outcome != ONGOING, info


def load_runner(path, device, *, training=False):
    net = ActorCritic().to(device)
    for model in (net.actor, net.critic):
        model[0] = nn.Linear(OBS_DIM, model[0].out_features, device=device)
    if path is not None:
        saved = torch.load(path, weights_only=True, map_location=device)
        if saved.get("policy") != "braking_runner" or saved.get("obs_dim") != OBS_DIM:
            raise ValueError(f"{path} is not a compatible braking runner checkpoint")
        net.actor.load_state_dict(saved["actor"])
        net.critic.load_state_dict(saved["critic"])
        with torch.no_grad():
            net.log_std.copy_(saved["log_std"].clamp(max=-1.2) if training else saved["log_std"])
    return net


def ppo_update(net, opt, transitions, gamma, warm, *, grad_clip=1.):
    obs, raw, logp, vals, next_vals, dones, rewards = map(torch.stack, zip(*transitions))
    adv = advantages(rewards, vals, next_vals, dones, gamma)
    returns = (adv + vals).flatten()
    adv = adv.flatten()
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    obs, raw, logp = (item.flatten(0, 1) for item in (obs, raw, logp))
    for _ in range(5):
        for idx in torch.randperm(len(adv), device=obs.device).chunk(4):
            loss = 0.5 * (net.critic(obs[idx]).squeeze(-1) - returns[idx]).square().mean()
            if not warm:
                dist = net.dist(obs[idx])
                ratio = (dist.log_prob(raw[idx]).sum(-1) - logp[idx]).exp()
                loss -= torch.minimum(ratio * adv[idx], ratio.clamp(0.8, 1.2) * adv[idx]).mean()
                loss -= 0.002 * dist.entropy().sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), grad_clip, error_if_nonfinite=True)
            opt.step()


def train(a):
    torch.manual_seed(a.seed)
    net = load_runner(a.init, a.device, training=True)
    chasers = FrozenChasers(CHASER_POOL, a.device, 0.3)
    game = RunnerGame(a.envs, a.device, a.checkpoint, a.seed, chasers)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    out = run_path(a.name)
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    def save(path):
        torch.save(dict(actor=net.actor.state_dict(), critic=net.critic.state_dict(),
                        log_std=net.log_std.detach().cpu(), obs_dim=OBS_DIM, policy="braking_runner"), path)

    with (out / "log.jsonl").open("w") as log:
        obs = game.obs()
        for it in range(a.iters):
            transitions, stats = [], []
            for _ in range(a.cycles):
                with torch.no_grad():
                    dist = net.dist(obs)
                    raw = dist.sample()
                    logp = dist.log_prob(raw).sum(-1)
                    value = net.critic(obs).squeeze(-1)
                    reward, done, info = game.step(raw)
                    game.reset(done)
                    successor = game.obs()
                    next_value = net.critic(successor).squeeze(-1).masked_fill(done, 0.)
                    transitions.append((obs, raw, logp, value, next_value, done, reward))
                    stats.append(info)
                    obs = successor
            warm = it < a.critic_warmup
            ppo_update(net, opt, transitions, a.gamma, warm)
            outcome = torch.cat([info["outcome"] for info in stats])
            time_s = torch.cat([info["time_s"] for info in stats])
            parts = torch.cat([info["parts"] for info in stats])
            counts = torch.bincount(outcome, minlength=len(OUTCOMES)).tolist()
            ended = sum(counts[1:])
            rates = {name: count / ended if ended else None for name, count in zip(OUTCOMES[1:], counts[1:])}
            row = dict(iter=it + 1, episodes=ended, **rates, mean_time_survived_s=(
                time_s[outcome != ONGOING].mean().item() if ended else None),
                mean_reward=parts.sum(dim=-1).mean().item(),
                reward_parts=dict(zip(REWARD_PARTS, parts.mean(dim=0).tolist())),
                std=net.log_std.exp().tolist(), critic_warmup=warm, elapsed_s=time.perf_counter() - started)
            line = json.dumps(row, allow_nan=False)
            log.write(line + "\n")
            log.flush()
            print(line, flush=True)
            if (it + 1) % 25 == 0:
                save(out / f"runner-{it + 1}.pt")
    if a.iters % 25:
        save(out / f"runner-{a.iters}.pt")
    save(out / "runner.pt")


def add_args(parser, name):
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", default=name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_args(parser, "runner-nav")
    parser.add_argument("--init", type=lambda value: None if value == "none" else Path(value))
    parser.add_argument("--iters", type=int, default=150)
    parser.add_argument("--envs", type=int, default=2048)
    parser.add_argument("--cycles", type=int, default=8)
    parser.add_argument("--critic-warmup", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    args = parser.parse_args()
    if min(args.iters, args.envs, args.cycles) < 1 or args.critic_warmup < 0 or not 0. < args.gamma <= 1.:
        parser.error("iters, envs and cycles must be positive, warm-up nonnegative and gamma in (0, 1]")
    train(args)
