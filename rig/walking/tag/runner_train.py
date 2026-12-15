"""Runner school: teach a rider to flee from a scripted chaser, on the stand-in.

Mirror of the chaser's training (nav_train.py): the same 11-number observation, where the "goal" is now the
chaser's position and velocity, and the same command limits. The scripted chaser is held to the same speed and
turn rules as a rider, so the runner cannot simply outrun it: it has to dodge, turn and use the walls.

Logged as nav_train logs: "success" = escaped (lasted the full 30 s), "off" = caught.
"""
import argparse
import math
import torch

import nav_train as nt
from nav_train import (ARENA_HALF, CYCLE_S, EPISODE_CYCLES, SAFE_HALF, TURN_LIMIT, WALL_GAP, StandIn, fast,
                       limit_turn_change)

CATCH_RADIUS = .5                 # body to body, rider centres
CHASER_SPEED = (.2, .6)           # per episode; 0.6 m/s is a rider's top speed
CHASER_LEAD = (0., 1.)            # seconds of lead when aiming at the runner (0 = pure pursuit)


def chaser_init(k, rand, me_xy, chaser_xy):
    """Per-episode chaser settings for k new episodes: top speed, lead, heading (facing the runner), speed 0."""
    top = CHASER_SPEED[0] + (CHASER_SPEED[1] - CHASER_SPEED[0]) * rand(k)
    lead = CHASER_LEAD[0] + (CHASER_LEAD[1] - CHASER_LEAD[0]) * rand(k)
    d = me_xy - chaser_xy
    return top, lead, torch.atan2(d[:, 1], d[:, 0]), torch.zeros_like(top)


def chaser_step(goal, c_head, c_speed, c_top, c_lead, me_xy, me_head, me_v):
    """Scripted chaser, one cycle, under the same speed and turn rules as a rider. Returns goal, vel, head, speed."""
    my_vel = me_v[:, None] * torch.stack([torch.cos(me_head), torch.sin(me_head)], -1)
    aim = me_xy + c_lead[:, None] * my_vel - goal
    want = torch.atan2(aim[:, 1], aim[:, 0])
    err = torch.atan2(torch.sin(want - c_head), torch.cos(want - c_head))
    target = torch.where(err.abs() > 1.2, c_top * .4, c_top)      # slow down for sharp turns, as a rider must
    c_speed = c_speed + (target - c_speed).clamp(-nt.SPEED_STEP, nt.SPEED_STEP)
    turn_max = TURN_LIMIT * (1. - .75 * fast(c_speed))
    c_head = c_head + (err / CYCLE_S).clamp(-turn_max, turn_max) * CYCLE_S
    vel = c_speed[:, None] * torch.stack([torch.cos(c_head), torch.sin(c_head)], -1)
    lim = ARENA_HALF - WALL_GAP
    return (goal + vel * CYCLE_S).clamp(-lim, lim), vel, c_head, c_speed


WALL_CRASH_SPEED = .15   # m/s into a wall: on the real walker, walking into a wall at speed is a fall (runner4: 160 of
                         # 164 falls were within 0.5 m of a wall). Being near a wall still costs nothing.
CRUISE = .45      # m/s: above this the walker gets risky if held for long (runner2 held 0.57 m/s and fell in half its games)


def runner_reward(dist0, dist1, change, caught, escaped, speed):
    """Staying alive pays a little each cycle, gaining distance pays, being caught costs, lasting 30 s pays.
    Speed above CRUISE costs a little every cycle: short bursts to dodge are cheap, holding top speed for the
    whole game costs about as much as being caught."""
    over = ((speed - CRUISE) / (.6 - CRUISE)).clamp(0., 1.)
    return (.1 + .5 * (dist1 - dist0).clamp(max=.5) - .06 * change - .15 * over
            - 5. * caught.float() + 2. * escaped.float())


class RunnerSchool(StandIn):
    def reset(self, m):
        k = int(m.sum())
        if k == 0:
            return
        super().reset(m)          # rider state, stand-in parameters, a point 1-5 m away (moving=True)
        if not hasattr(self, "c_top"):
            self.c_top = torch.zeros(self.n, device=self.dev)
            self.c_lead = torch.zeros(self.n, device=self.dev)
            self.c_head = torch.zeros(self.n, device=self.dev)
            self.c_speed = torch.zeros(self.n, device=self.dev)
        self.c_top[m], self.c_lead[m], self.c_head[m], self.c_speed[m] = chaser_init(
            k, self.rand, self.state[m, :2], self.goal[m])
        self.goal_vel[m] = 0.

    def step(self, cmd, cmd_unit):
        f, p, s = self.fit, self.par, self.state
        cmd = limit_turn_change(cmd, self.prev_cmd)
        self.prev_cmd = cmd.clone()
        dist0 = torch.linalg.norm(self.goal - s[:, :2], dim=-1)
        v_target = p[:, 1] * cmd[:, 0] + f["speed"]["bias"]
        side = torch.where(cmd[:, 1] >= 0., self.turn_side[0], self.turn_side[1])
        w_target = p[:, 3] * side * cmd[:, 1] + p[:, 4]
        v_new = s[:, 3] + p[:, 0] * (v_target - s[:, 3]) + f["speed"]["noise"] * p[:, 5] * torch.randn(
            self.n, device=self.dev, generator=self.gen)
        w_new = s[:, 4] + p[:, 2] * (w_target - s[:, 4]) + f["turn"]["noise"] * p[:, 5] * torch.randn(
            self.n, device=self.dev, generator=self.gen)
        v_avg, w_avg = .5 * (s[:, 3] + v_new), .5 * (s[:, 4] + w_new)
        h_mid = s[:, 2] + .5 * w_avg * CYCLE_S
        s[:, 0] += v_avg * torch.cos(h_mid) * CYCLE_S
        s[:, 1] += v_avg * torch.sin(h_mid) * CYCLE_S
        s[:, 2] = torch.atan2(torch.sin(s[:, 2] + w_avg * CYCLE_S), torch.cos(s[:, 2] + w_avg * CYCLE_S))
        lim = ARENA_HALF - WALL_GAP
        into = ((s[:, 0].abs() > lim) & (s[:, 0] * torch.cos(s[:, 2]) * v_avg > 0) |
                (s[:, 1].abs() > lim) & (s[:, 1] * torch.sin(s[:, 2]) * v_avg > 0))
        crashed = into & (v_avg.abs() > WALL_CRASH_SPEED)
        s[:, :2] = s[:, :2].clamp(-lim, lim)
        s[:, 3], s[:, 4] = v_new, w_new
        self.goal, self.goal_vel, self.c_head, self.c_speed = chaser_step(
            self.goal, self.c_head, self.c_speed, self.c_top, self.c_lead, s[:, :2], s[:, 2], s[:, 3])
        self.t += 1
        dist1 = torch.linalg.norm(self.goal - s[:, :2], dim=-1)
        caught = (dist1 < CATCH_RADIUS) & ~crashed
        escaped = (self.t >= EPISODE_CYCLES) & ~caught & ~crashed
        change = ((cmd_unit - self.last_cmd) ** 2).sum(-1)
        reward = torch.where(crashed, torch.full_like(dist0, -10.),
                             runner_reward(dist0, dist1, change, caught, escaped, cmd[:, 0]))
        self.last_cmd = cmd_unit.detach().clone()
        done = caught | escaped | crashed
        # "timeout" slot = crashed into a wall (counts as a fall)
        info = dict(reached=escaped, off=caught, timeout=crashed, t=self.t.clone())
        return reward, done, info


if __name__ == "__main__":
    nt.StandIn = RunnerSchool
    p = argparse.ArgumentParser()
    p.add_argument("--iters", type=int, default=400)
    p.add_argument("--envs", type=int, default=4096)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", default="runner1")
    p.add_argument("--init", default=None)
    p.add_argument("--standin", default=str(nt.HERE / "standin-m4n.json"))
    a = p.parse_args()
    a.moving = True
    nt.train(a)
