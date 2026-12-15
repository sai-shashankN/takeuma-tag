"""Stage 1 of tag: train a navigator that takes the walker from X to a goal Y, on the fast stand-in.

The navigator decides once per 0.8 s gait cycle and outputs (speed, turn) commands for the frozen walker.
The stand-in (standin.json, fitted from the real walker) moves a point with heading: measured speed and turn rate
follow the commands with a fitted per-cycle lag, gain, bias and noise, randomised per episode.

python rig/walking/tag/nav_train.py [--iters 300] [--envs 4096] [--name nav1]
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
CYCLE_S = .8
SPEED_RANGE = (-.3, .6)   # 0.6 m/s: the fastest the walker was tested at
TURN_LIMIT = float(os.environ.get("TURN_LIMIT", ".6"))  # must match the walker checkpoint
ARENA_HALF = float(os.environ.get("ARENA_HALF", "16"))  # 32 x 32 m arena closed by solid walls
WALL_GAP = .4            # the rider's centre stays at least this far from a wall (stilts and arms reach out)
SAFE_HALF = ARENA_HALF - .6   # the runner and the starts stay inside this
GOAL_RADIUS = .3
TURN_STEP = .3           # the turn command may change at most this much per cycle (fast reversals made it fall)
TURN_STEP_FAST = .15     # ... and only half that near top speed
SPEED_STEP = .2          # forward speed may rise or drop at most this much per cycle (sudden braking or launching fell)


def fast(speed):
    """0 at 0.3 m/s and below, 1 at 0.6 m/s."""
    return ((speed - .3) / .3).clamp(0., 1.)


def limit_turn_change(cmd, prev):
    """prev: (n, 2) previous (speed, turn) actually sent."""
    step = TURN_STEP - (TURN_STEP - TURN_STEP_FAST) * fast(prev[:, 0])
    turn = prev[:, 1] + torch.maximum(torch.minimum(cmd[:, 1] - prev[:, 1], step), -step)
    floor = torch.where(prev[:, 0] > 0., prev[:, 0] - SPEED_STEP, torch.full_like(prev[:, 0], -1.))
    ceiling = prev[:, 0].clamp_min(0.) + SPEED_STEP
    speed = torch.minimum(torch.maximum(cmd[:, 0], floor), ceiling)
    return torch.stack([speed, turn], dim=-1)
EPISODE_CYCLES = 38      # ~30 s
OBS_DIM = 11


RUNNER_MODES = ("still", "straight", "wander", "flee")
RUNNER_MIX = (.2, .25, .25, .3)        # stage 2 mix of runner behaviours
RUNNER_SPEED = (.1, .4)                # always slower than the walker's 0.7 m/s
RUNNER_TURN = .6                       # rad/s, like the walker's own turn limit


def move_runner(goal, vel, mode, chaser, rand, randn):
    """Scripted runner, one cycle. mode: 0 still, 1 straight (bounces off the walls), 2 wander, 3 flee.
    rand/randn: callables giving uniform / normal tensors of shape (n,)."""
    n = goal.shape[0]
    speed = torch.linalg.norm(vel, dim=-1)
    ang = torch.atan2(vel[:, 1], vel[:, 0])
    turn = (mode == 2) & (rand(n) < .15)
    ang = torch.where(turn, ang + (2 * rand(n) - 1) * 2., ang)
    away = goal - chaser
    away = away / torch.linalg.norm(away, dim=-1, keepdim=True).clamp_min(1e-6)
    # Flee: away from the chaser, pushed back from walls so it slides along them instead of sticking.
    margin = .8
    wall = -torch.sign(goal) * ((goal.abs() - (SAFE_HALF - margin)) / margin).clamp(0., 1.) * 1.5
    flee = away + wall
    flee_ang = torch.atan2(flee[:, 1], flee[:, 0]) + .3 * randn(n)
    old = torch.atan2(vel[:, 1], vel[:, 0])
    want = torch.where(mode == 3, flee_ang, ang)
    # The runner is a rider too: it turns at most RUNNER_TURN rad/s (still instant for wander's random picks
    # would be unfair, so those are limited as well).
    step = torch.atan2(torch.sin(want - old), torch.cos(want - old)).clamp(-RUNNER_TURN * CYCLE_S, RUNNER_TURN * CYCLE_S)
    ang = old + step
    vel = speed[:, None] * torch.stack([torch.cos(ang), torch.sin(ang)], -1)
    new = goal + vel * CYCLE_S
    over = new.abs() > SAFE_HALF
    vel = torch.where(over, -vel, vel)
    return new.clamp(-SAFE_HALF, SAFE_HALF), vel


def obs_from(state, goal, goal_vel, last_cmd):
    x, y, h, v, w = state.unbind(-1)
    dx, dy = goal[:, 0] - x, goal[:, 1] - y
    dist = torch.sqrt(dx * dx + dy * dy)
    bearing = torch.atan2(dy, dx) - h
    c, s = torch.cos(h), torch.sin(h)
    gvx = c * goal_vel[:, 0] + s * goal_vel[:, 1]
    gvy = -s * goal_vel[:, 0] + c * goal_vel[:, 1]
    # Distance to the walls (information only: being near a wall costs nothing). Saturates 4 m out.
    wall_x = ((ARENA_HALF - WALL_GAP - x.abs()) / 4.).clamp(max=1.)
    wall_y = ((ARENA_HALF - WALL_GAP - y.abs()) / 4.).clamp(max=1.)
    return torch.stack([(dist / 4.).clamp(max=3.), torch.sin(bearing), torch.cos(bearing), v / .7, w / TURN_LIMIT,
                        last_cmd[:, 0], last_cmd[:, 1], gvx / .7, gvy / .7, wall_x, wall_y], dim=-1)


def scale_action(raw):
    """Policy output in [-1, 1]^2 -> (speed, turn)."""
    a = torch.tanh(raw)
    lo, hi = SPEED_RANGE
    speed = lo + (a[:, 0] + 1) * .5 * (hi - lo)
    # Fast turns only at moderate speed: above 0.3 m/s the turn limit shrinks, to a quarter (0.15 rad/s) at 0.6 m/s
    # (full-speed sharp turns and quick left-right swings were what made the walker fall).
    turn_max = TURN_LIMIT * (1. - .75 * fast(speed))
    # Backing up: sharp turns only near standstill, half the limit at -0.15 m/s and below.
    turn_max = turn_max * (1. - .5 * (-speed / .15).clamp(0., 1.))
    return torch.stack([speed, a[:, 1] * turn_max], dim=-1), a


class StandIn:
    def __init__(self, n, device, fit, gen, moving=False):
        self.n, self.dev, self.fit, self.gen, self.moving = n, device, fit, gen, moving
        self.mode = torch.zeros(n, dtype=torch.long, device=device)
        self.state = torch.zeros(n, 5, device=device)     # x, y, heading, measured v, measured w
        self.goal = torch.zeros(n, 2, device=device)
        self.goal_vel = torch.zeros(n, 2, device=device)
        self.last_cmd = torch.zeros(n, 2, device=device)
        self.prev_cmd = torch.zeros(n, 2, device=device)
        self.t = torch.zeros(n, dtype=torch.long, device=device)
        self.par = torch.zeros(n, 6, device=device)       # a_v, g_v, a_w, g_w, b_w, noise scale
        t = fit["turn"]
        # Per-side turn gain relative to the mean gain (1, 1 when the fit is symmetric).
        self.turn_side = (t.get("gain_left", t["gain"]) / t["gain"], t.get("gain_right", t["gain"]) / t["gain"])
        self.reset(torch.ones(n, dtype=torch.bool, device=device))

    def rand(self, *shape):
        return torch.rand(*shape, device=self.dev, generator=self.gen)

    def reset(self, m):
        k = int(m.sum())
        if k == 0:
            return
        start = (2 * self.rand(k, 2) - 1) * (SAFE_HALF - .5)
        head = (2 * self.rand(k) - 1) * math.pi
        goal = torch.empty(k, 2, device=self.dev)
        todo = torch.ones(k, dtype=torch.bool, device=self.dev)
        for _ in range(20):
            r = 1. + (4. if self.moving else 2.5) * self.rand(k)
            ang = (2 * self.rand(k) - 1) * math.pi
            cand = start + torch.stack([r * torch.cos(ang), r * torch.sin(ang)], -1)
            ok = todo & (cand.abs() <= SAFE_HALF).all(-1)
            goal[ok] = cand[ok]
            todo &= ~ok
            if not todo.any():
                break
        goal[todo] = (start[todo] * -.5)   # fallback: toward the middle
        s, f = self.state, self.fit
        s[m] = torch.stack([start[:, 0], start[:, 1], head, torch.zeros(k, device=self.dev),
                            torch.zeros(k, device=self.dev)], -1)
        self.goal[m] = goal
        self.goal_vel[m] = 0.
        if self.moving:
            mode = torch.multinomial(torch.tensor(RUNNER_MIX, device=self.dev), k, replacement=True,
                                     generator=self.gen)
            spd = RUNNER_SPEED[0] + (RUNNER_SPEED[1] - RUNNER_SPEED[0]) * self.rand(k)
            ang = (2 * self.rand(k) - 1) * math.pi
            vel = spd[:, None] * torch.stack([torch.cos(ang), torch.sin(ang)], -1)
            self.goal_vel[m] = torch.where((mode == 0)[:, None], torch.zeros_like(vel), vel)
            self.mode[m] = mode
        self.last_cmd[m] = 0.
        self.prev_cmd[m] = 0.
        self.t[m] = 0

        def jitter(x, frac):
            return x * (1 + frac * (2 * self.rand(k) - 1))
        self.par[m] = torch.stack([
            jitter(torch.full((k,), f["speed"]["a"], device=self.dev), .3).clamp(.1, 1.),
            jitter(torch.full((k,), f["speed"]["gain"], device=self.dev), .15),
            jitter(torch.full((k,), f["turn"]["a"], device=self.dev), .3).clamp(.1, 1.),
            jitter(torch.full((k,), f["turn"]["gain"], device=self.dev), .15),
            f["turn"]["bias"] + .02 * (2 * self.rand(k) - 1),
            .5 + self.rand(k)], -1)

    def step(self, cmd, cmd_unit):
        f, p, s = self.fit, self.par, self.state
        cmd = limit_turn_change(cmd, self.prev_cmd)
        self.prev_cmd = cmd.clone()
        dist0 = torch.linalg.norm(self.goal - s[:, :2], dim=-1)
        bear0 = torch.atan2(self.goal[:, 1] - s[:, 1], self.goal[:, 0] - s[:, 0]) - s[:, 2]
        bear0 = torch.atan2(torch.sin(bear0), torch.cos(bear0)).abs()
        v_target = p[:, 1] * cmd[:, 0] + f["speed"]["bias"]
        # Left and right turns can follow their commands differently (fitted per side).
        side = torch.where(cmd[:, 1] >= 0., self.turn_side[0], self.turn_side[1])
        w_target = p[:, 3] * side * cmd[:, 1] + p[:, 4]
        v_new = s[:, 3] + p[:, 0] * (v_target - s[:, 3]) + f["speed"]["noise"] * p[:, 5] * torch.randn(
            self.n, device=self.dev, generator=self.gen)
        w_new = s[:, 4] + p[:, 2] * (w_target - s[:, 4]) + f["turn"]["noise"] * p[:, 5] * torch.randn(
            self.n, device=self.dev, generator=self.gen)
        # Integrate over the cycle with the average of old and new rates.
        v_avg, w_avg = .5 * (s[:, 3] + v_new), .5 * (s[:, 4] + w_new)
        h_mid = s[:, 2] + .5 * w_avg * CYCLE_S
        s[:, 0] += v_avg * torch.cos(h_mid) * CYCLE_S
        s[:, 1] += v_avg * torch.sin(h_mid) * CYCLE_S
        s[:, 2] = torch.atan2(torch.sin(s[:, 2] + w_avg * CYCLE_S), torch.cos(s[:, 2] + w_avg * CYCLE_S))
        # Solid walls: the rider is stopped by them (no penalty, no ending).
        s[:, :2] = s[:, :2].clamp(-(ARENA_HALF - WALL_GAP), ARENA_HALF - WALL_GAP)
        s[:, 3], s[:, 4] = v_new, w_new
        if self.moving:
            self.goal, self.goal_vel = move_runner(
                self.goal, self.goal_vel, self.mode, s[:, :2], self.rand,
                lambda k: torch.randn(k, device=self.dev, generator=self.gen))
        self.t += 1
        dist1 = torch.linalg.norm(self.goal - s[:, :2], dim=-1)
        bear1 = torch.atan2(self.goal[:, 1] - s[:, 1], self.goal[:, 0] - s[:, 0]) - s[:, 2]
        bear1 = torch.atan2(torch.sin(bear1), torch.cos(bear1)).abs()
        reached = dist1 < GOAL_RADIUS
        off = torch.zeros_like(reached)   # walls now: nobody leaves the arena
        timeout = self.t >= EPISODE_CYCLES
        change = ((cmd_unit - self.last_cmd) ** 2).sum(-1)
        reward = (2. * (dist0 - dist1) + .3 * (bear0 - bear1) - .05 - .06 * change
                  + 5. * reached.float())
        self.last_cmd = cmd_unit.detach().clone()
        done = reached | off | timeout
        info = dict(reached=reached, off=off, timeout=timeout & ~reached & ~off, t=self.t.clone())
        return reward, done, info

    def obs(self):
        return obs_from(self.state, self.goal, self.goal_vel, self.last_cmd)


class ActorCritic(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        def mlp(out):
            return nn.Sequential(nn.Linear(OBS_DIM, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                 nn.Linear(hidden, out))
        self.actor, self.critic = mlp(2), mlp(1)
        self.log_std = nn.Parameter(torch.full((2,), -.5))

    def dist(self, obs):
        return torch.distributions.Normal(self.actor(obs), self.log_std.exp())


def train(args):
    dev = torch.device(args.device)
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    torch.manual_seed(args.seed)
    fit = json.loads(Path(args.standin).read_text())
    env = StandIn(args.envs, dev, fit, gen, moving=args.moving)
    net = ActorCritic().to(dev)
    if args.init:
        saved = torch.load(args.init, map_location=dev, weights_only=True)
        net.actor.load_state_dict(saved["actor"])
        print("actor warm-started from", args.init)
    opt = torch.optim.Adam(net.parameters(), lr=3e-4)
    out = HERE / "runs" / args.name
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log.jsonl", "w")
    T, gamma, lam = 24, .98, .95
    started = time.time()
    for it in range(args.iters):
        obs_b, act_b, logp_b, val_b, rew_b, done_b = [], [], [], [], [], []
        stats = dict(reached=0, off=0, timeout=0, t_reach=0.)
        obs = env.obs()
        for _ in range(T):
            with torch.no_grad():
                d = net.dist(obs)
                raw = d.sample()
                logp = d.log_prob(raw).sum(-1)
                val = net.critic(obs).squeeze(-1)
            cmd, unit = scale_action(raw)
            rew, done, info = env.step(cmd, unit)
            obs_b.append(obs); act_b.append(raw); logp_b.append(logp); val_b.append(val)
            rew_b.append(rew); done_b.append(done.float())
            stats["reached"] += int(info["reached"].sum()); stats["off"] += int(info["off"].sum())
            stats["timeout"] += int(info["timeout"].sum())
            stats["t_reach"] += float((info["t"] * info["reached"]).sum()) * CYCLE_S
            env.reset(done)
            obs = env.obs()
        with torch.no_grad():
            last_val = net.critic(obs).squeeze(-1)
        adv = torch.zeros(T, args.envs, device=dev)
        gae = torch.zeros(args.envs, device=dev)
        for t in reversed(range(T)):
            nxt = last_val if t == T - 1 else val_b[t + 1]
            delta = rew_b[t] + gamma * nxt * (1 - done_b[t]) - val_b[t]
            gae = delta + gamma * lam * (1 - done_b[t]) * gae
            adv[t] = gae
        ret = adv + torch.stack(val_b)
        O, A, LP, ADV, RET = (torch.stack(obs_b).flatten(0, 1), torch.stack(act_b).flatten(0, 1),
                              torch.stack(logp_b).flatten(0, 1), adv.flatten(), ret.flatten())
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        n = O.shape[0]
        for _ in range(5):
            perm = torch.randperm(n, device=dev)
            for i in range(0, n, n // 4):
                idx = perm[i:i + n // 4]
                d = net.dist(O[idx])
                lp = d.log_prob(A[idx]).sum(-1)
                ratio = (lp - LP[idx]).exp()
                pl = -torch.min(ratio * ADV[idx], ratio.clamp(.8, 1.2) * ADV[idx]).mean()
                vl = (net.critic(O[idx]).squeeze(-1) - RET[idx]).pow(2).mean()
                loss = pl + .5 * vl - .002 * d.entropy().sum(-1).mean()
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
        ended = stats["reached"] + stats["off"] + stats["timeout"]
        row = dict(iter=it, success=stats["reached"] / max(ended, 1), off=stats["off"] / max(ended, 1),
                   timeout=stats["timeout"] / max(ended, 1),
                   mean_time_to_goal_s=stats["t_reach"] / max(stats["reached"], 1),
                   mean_reward=float(torch.stack(rew_b).mean()), std=net.log_std.exp().tolist(),
                   elapsed_s=time.time() - started)
        log.write(json.dumps(row) + "\n"); log.flush()
        if it % 20 == 0 or it == args.iters - 1:
            print(f"it {it:4d} success {row['success']:.3f} off {row['off']:.3f} timeout {row['timeout']:.3f} "
                  f"t_goal {row['mean_time_to_goal_s']:.1f}s  {row['elapsed_s']:.0f}s", flush=True)
    torch.save(dict(actor=net.actor.state_dict(), log_std=net.log_std.detach().cpu(), obs_dim=OBS_DIM),
               out / "navigator.pt")
    print("saved", out / "navigator.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--iters", type=int, default=300)
    p.add_argument("--envs", type=int, default=4096)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", default="nav1")
    p.add_argument("--moving", action="store_true", help="stage 2: scripted moving runner")
    p.add_argument("--init", default=None, help="navigator.pt to warm-start the actor from")
    p.add_argument("--standin", default=str(HERE / "standin-m4n.json"))
    train(p.parse_args())
