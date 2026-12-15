"""Fine-tune the navigator on the real walker physics: thousands of riders at once on the GPU.

The stand-in never falls, so a navigator trained only on it cannot learn which command patterns knock the rider
over. Here the frozen walker runs in the walled arena (MuJoCo Warp, with shoves), the navigator sends (speed, turn)
once per 0.8 s gait cycle, and a fall ends the episode with a penalty.

python rig/walking/tag/nav_gpu.py --init runs/chase5/navigator.pt --name chase6 [--iters 150] [--envs 2048]
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("TAKEUMA_MODEL", str(HERE.parents[1] / "takeuma_v4.2-arena.xml"))
os.environ.setdefault("HEADING_FRAME", "1")
os.environ.setdefault("HIP_TURN_RIGHT", ".36")
os.environ.setdefault("RANDOM_HEADING", "1")
os.environ["YAW_CHANGE_S"] = "0"      # only the navigator changes the commands
os.environ["SPEED_CHANGE_S"] = "0"
sys.path[:0] = [str(HERE.parent / "rl-clock"), str(HERE.parents[1]), str(HERE.parent / "v4")]

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import warp as wp  # noqa: E402
import mujoco_warp as mjw  # noqa: E402

import env as clock_env  # noqa: E402
import play  # noqa: E402
from rsl_rl.utils import resolve_class  # noqa: E402
from nav_train import (ActorCritic, CYCLE_S, EPISODE_CYCLES, GOAL_RADIUS, RUNNER_MIX, RUNNER_SPEED, SAFE_HALF,  # noqa: E402
                       limit_turn_change, move_runner, obs_from, scale_action)
from walker import CYCLE_STEPS, DEFAULT_CHECKPOINT, SPEED_RANGE, TURN_LIMIT  # noqa: E402
import runner_train as rt  # noqa: E402

FALL_PENALTY = 10.


class RealNav:
    def __init__(self, n, device, checkpoint, seed=0, moving=True, role="chaser"):
        self.n, self.dev, self.moving, self.role = n, torch.device(device), moving, role
        self.gen = torch.Generator(device=self.dev).manual_seed(seed + 7)
        self.env = clock_env.ClockEnv(n, device, seed=seed, m4c=True)
        saved = torch.load(checkpoint, map_location=self.dev, weights_only=True)
        cfg = play.training_config(hips=self.env.rig.hip_pitch, m4b=True, m4c=True)
        actor_class, actor_cfg = resolve_class(cfg["actor"])
        self.actor = actor_class(self.env.get_observations(), cfg["obs_groups"], "actor", self.env.num_actions,
                                 **actor_cfg).to(self.dev)
        play.load_steering_weights(self.actor, saved["actor_state_dict"])
        self.actor.eval()
        self.goal = torch.zeros(n, 2, device=self.dev)
        self.goal_vel = torch.zeros(n, 2, device=self.dev)
        self.mode = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.meas = torch.zeros(n, 2, device=self.dev)       # measured forward speed, turn rate
        self.last_cmd = torch.zeros(n, 2, device=self.dev)
        self.prev_cmd = torch.zeros(n, 2, device=self.dev)
        self.t = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.record = None            # set to a list to keep qpos of the first record_n envs every env step
        self.record_n = 0
        self.reset(torch.ones(n, dtype=torch.bool, device=self.dev))

    def rand(self, *shape):
        return torch.rand(*shape, device=self.dev, generator=self.gen)

    def randn(self, k):
        return torch.randn(k, device=self.dev, generator=self.gen)

    def pose(self):
        d, r = self.env.data, self.env.rig
        xy = wp.to_torch(d.xpos)[:, r.rider, :2]
        fwd = wp.to_torch(d.xmat)[:, r.rider, :2, 0]
        return torch.cat([xy, torch.atan2(fwd[:, 1], fwd[:, 0])[:, None]], -1)

    def reset(self, m):
        k = int(m.sum())
        if k == 0:
            return
        e, r = self.env, self.env.rig
        e.reset(m)                                   # fresh mounted pose, random heading
        start = (2 * self.rand(k, 2) - 1) * (SAFE_HALF - .5)
        with e.scope():
            q = wp.to_torch(e.data.qpos)
            base = r.model.joint("rider_base").qposadr[0]
            idx = m.nonzero().squeeze(-1)
            q[idx, base] = start[:, 0]
            q[idx, base + 1] = start[:, 1]
            mjw.kinematics(e.model, e.data)
            mjw.forward(e.model, e.data)
        # Goal / runner 1-5 m away, inside the arena.
        goal = torch.empty(k, 2, device=self.dev)
        todo = torch.ones(k, dtype=torch.bool, device=self.dev)
        for _ in range(20):
            dist = 1. + 4. * self.rand(k)
            ang = (2 * self.rand(k) - 1) * math.pi
            cand = start + torch.stack([dist * torch.cos(ang), dist * torch.sin(ang)], -1)
            ok = todo & (cand.abs() <= SAFE_HALF).all(-1)
            goal[ok] = cand[ok]
            todo &= ~ok
            if not todo.any():
                break
        goal[todo] = start[todo] * .9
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
        if self.role == "runner":     # the point is now a scripted chaser
            if not hasattr(self, "c_top"):
                z = torch.zeros(self.n, device=self.dev)
                self.c_top, self.c_lead, self.c_head, self.c_speed = z.clone(), z.clone(), z.clone(), z.clone()
            self.c_top[m], self.c_lead[m], self.c_head[m], self.c_speed[m] = rt.chaser_init(
                k, self.rand, start, goal)
            self.goal_vel[m] = 0.
        self.meas[m] = 0.
        self.last_cmd[m] = 0.
        self.prev_cmd[m] = 0.
        self.t[m] = 0

    def obs(self):
        p = self.pose()
        state = torch.cat([p, self.meas], -1)
        return obs_from(state, self.goal, self.goal_vel, self.last_cmd)

    def step(self, cmd, cmd_unit):
        e = self.env
        cmd = limit_turn_change(cmd, self.prev_cmd)
        self.prev_cmd = cmd.clone()
        p0 = self.pose()
        dist0 = torch.linalg.norm(self.goal - p0[:, :2], dim=-1)
        bear0 = torch.atan2(self.goal[:, 1] - p0[:, 1], self.goal[:, 0] - p0[:, 0]) - p0[:, 2]
        bear0 = torch.atan2(torch.sin(bear0), torch.cos(bear0)).abs()
        e.command.copy_(cmd[:, 0].clamp(*SPEED_RANGE))
        e.yaw_command.copy_(cmd[:, 1].clamp(-TURN_LIMIT, TURN_LIMIT))
        fell = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        for _ in range(CYCLE_STEPS):
            with torch.no_grad():
                action = self.actor(e.get_observations())
            _, _, _, extras = e.step(action, auto_reset=False)
            fell |= extras["fall_cause"] != 0
            if self.record is not None:
                self.record.append(wp.to_torch(e.data.qpos)[:self.record_n].cpu().clone())
        p1 = self.pose()
        dh = torch.atan2(torch.sin(p1[:, 2] - p0[:, 2]), torch.cos(p1[:, 2] - p0[:, 2]))
        v = ((p1[:, 0] - p0[:, 0]) * torch.cos(p0[:, 2]) + (p1[:, 1] - p0[:, 1]) * torch.sin(p0[:, 2])) / CYCLE_S
        self.meas = torch.stack([v, dh / CYCLE_S], -1)
        if self.role == "runner":
            self.goal, self.goal_vel, self.c_head, self.c_speed = rt.chaser_step(
                self.goal, self.c_head, self.c_speed, self.c_top, self.c_lead, p1[:, :2], p1[:, 2], v)
        elif self.moving:
            self.goal, self.goal_vel = move_runner(self.goal, self.goal_vel, self.mode, p1[:, :2], self.rand,
                                                   self.randn)
        self.t += 1
        dist1 = torch.linalg.norm(self.goal - p1[:, :2], dim=-1)
        bear1 = torch.atan2(self.goal[:, 1] - p1[:, 1], self.goal[:, 0] - p1[:, 0]) - p1[:, 2]
        bear1 = torch.atan2(torch.sin(bear1), torch.cos(bear1)).abs()
        if self.role == "runner":
            # Logged under the chaser's names: "reached" = escaped (lasted 30 s), "timeout" = caught.
            caught = (dist1 < rt.CATCH_RADIUS) & ~fell
            escaped = (self.t >= EPISODE_CYCLES) & ~caught & ~fell
            change = ((cmd_unit - self.last_cmd) ** 2).sum(-1)
            reward = torch.where(fell, torch.zeros_like(dist0),
                                 rt.runner_reward(dist0, dist1, change, caught, escaped, cmd[:, 0])) - FALL_PENALTY * fell.float()
            self.last_cmd = cmd_unit.detach().clone()
            return reward, caught | escaped | fell, dict(reached=escaped, fell=fell, timeout=caught,
                                                         t=self.t.clone(), cmd=cmd)
        reached = (dist1 < GOAL_RADIUS) & ~fell
        timeout = (self.t >= EPISODE_CYCLES) & ~reached & ~fell
        change = ((cmd_unit - self.last_cmd) ** 2).sum(-1)
        progress = torch.where(fell, torch.zeros_like(dist0), 2. * (dist0 - dist1) + .3 * (bear0 - bear1))
        reward = progress - .05 - .06 * change + 5. * reached.float() - FALL_PENALTY * fell.float()
        self.last_cmd = cmd_unit.detach().clone()
        done = reached | fell | timeout
        return reward, done, dict(reached=reached, fell=fell, timeout=timeout, t=self.t.clone(),
                                  cmd=cmd)


def train(a):
    dev = torch.device(a.device)
    torch.manual_seed(a.seed)
    world = RealNav(a.envs, dev, a.checkpoint, seed=a.seed, moving=True, role=a.role)
    net = ActorCritic().to(dev)
    saved = torch.load(a.init, map_location=dev, weights_only=True)
    net.actor.load_state_dict(saved["actor"])
    if "log_std" in saved:
        net.log_std.data.copy_(saved["log_std"].to(dev).clamp(max=-1.2))   # fine-tune: start fairly sure
    else:
        net.log_std.data.fill_(-1.2)
    out = HERE / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    # Critic warm-up first (actor frozen), so the first policy steps are not driven by a random value estimate.
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    log = open(out / "log.jsonl", "w")
    T, gamma, lam = a.cycles, .98, .95
    started = time.time()

    def save(tag=""):
        torch.save(dict(actor=net.actor.state_dict(), log_std=net.log_std.detach().cpu(), critic=net.critic.state_dict(),
                        obs_dim=saved.get("obs_dim", 11)), out / f"navigator{tag}.pt")
    obs = world.obs()
    for it in range(a.iters):
        obs_b, act_b, logp_b, val_b, rew_b, done_b = [], [], [], [], [], []
        st = dict(reached=0, fell=0, timeout=0, t_reach=0., speed=0., turn=0.)
        for _ in range(T):
            with torch.no_grad():
                d = net.dist(obs)
                raw = d.sample()
                logp = d.log_prob(raw).sum(-1)
                val = net.critic(obs).squeeze(-1)
            cmd, unit = scale_action(raw)
            rew, done, info = world.step(cmd, unit)
            obs_b.append(obs); act_b.append(raw); logp_b.append(logp); val_b.append(val)
            rew_b.append(rew); done_b.append(done.float())
            for k in ("reached", "fell", "timeout"):
                st[k] += int(info[k].sum())
            st["t_reach"] += float((info["t"] * info["reached"]).sum()) * CYCLE_S
            st["speed"] += float(info["cmd"][:, 0].mean()) / T
            st["turn"] += float(info["cmd"][:, 1].abs().mean()) / T
            world.reset(done)
            obs = world.obs()
        with torch.no_grad():
            last_val = net.critic(obs).squeeze(-1)
        adv = torch.zeros(T, a.envs, device=dev)
        gae = torch.zeros(a.envs, device=dev)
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
        warm = it < a.critic_warmup
        for _ in range(5):
            perm = torch.randperm(n, device=dev)
            for i in range(0, n, n // 4):
                idx = perm[i:i + n // 4]
                vl = (net.critic(O[idx]).squeeze(-1) - RET[idx]).pow(2).mean()
                if warm:
                    loss = .5 * vl
                else:
                    dd = net.dist(O[idx])
                    lp = dd.log_prob(A[idx]).sum(-1)
                    ratio = (lp - LP[idx]).exp()
                    pl = -torch.min(ratio * ADV[idx], ratio.clamp(.8, 1.2) * ADV[idx]).mean()
                    loss = pl + .5 * vl - .002 * dd.entropy().sum(-1).mean()
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
        ended = st["reached"] + st["fell"] + st["timeout"]
        row = dict(iter=it, caught=st["reached"] / max(ended, 1), fell=st["fell"] / max(ended, 1),
                   timeout=st["timeout"] / max(ended, 1), episodes=ended,
                   mean_time_to_catch_s=st["t_reach"] / max(st["reached"], 1),
                   mean_speed_cmd=st["speed"], mean_abs_turn_cmd=st["turn"],
                   mean_reward=float(torch.stack(rew_b).mean()), std=net.log_std.exp().tolist(),
                   critic_warmup=warm, elapsed_s=time.time() - started)
        log.write(json.dumps(row) + "\n"); log.flush()
        print(f"it {it:4d} caught {row['caught']:.3f} fell {row['fell']:.3f} timeout {row['timeout']:.3f} "
              f"t {row['mean_time_to_catch_s']:.1f}s speed {row['mean_speed_cmd']:.2f} "
              f"{'(critic warm-up) ' if warm else ''}{row['elapsed_s']:.0f}s", flush=True)
        if (it + 1) % 25 == 0:
            save(f"-{it + 1}")
    save()
    print("saved", out / "navigator.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--init", required=True, help="navigator.pt to start from (stand-in trained)")
    p.add_argument("--name", default="chase6")
    p.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT), help="frozen walker")
    p.add_argument("--iters", type=int, default=150)
    p.add_argument("--envs", type=int, default=2048)
    p.add_argument("--cycles", type=int, default=8, help="navigator decisions per env per iteration")
    p.add_argument("--critic-warmup", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--role", default="chaser", choices=("chaser", "runner"),
                   help="runner: flee a scripted chaser (logged 'caught' = escaped, 'timeout' = caught)")
    train(p.parse_args())
