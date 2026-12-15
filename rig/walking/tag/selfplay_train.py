"""Stage 3 on the stand-in: a chaser and a runner, both learning, playing each other.

Each rider is a stand-in point with heading (fitted to the real walker), under the same command limits as before.
Both see the same 11 numbers as in their solo training, with the opponent in the place of the goal / chaser.
A game ends when the chaser gets within CATCH_RADIUS, when either rider walks into a wall (a fall: the other side
wins), or after 30 s (the runner wins).

To keep both sides honest, each game picks the opponent: usually the other side's latest network, sometimes an
older saved one (a pool), so neither forgets how to beat a style it beat before.
"""
import argparse
import json
import math
import time
import torch
import torch.nn as nn

import nav_train as nt
import runner_train as rt

POOL_EVERY = 25         # save a snapshot of each side into its pool this often
POOL_SIZE = 8
POOL_PROB = .3          # share of games against an older opponent


def new_state(k, dev, rand):
    s = torch.zeros(k, 5, device=dev)
    s[:, :2] = (2 * rand(k, 2) - 1) * (nt.SAFE_HALF - .5)
    s[:, 2] = (2 * rand(k) - 1) * math.pi
    return s


def stand_in_params(k, fit, dev, rand):
    def jitter(v, frac):
        return torch.full((k,), v, device=dev) * (1 + frac * (2 * rand(k) - 1))
    return torch.stack([jitter(fit["speed"]["a"], .3).clamp(.1, 1.), jitter(fit["speed"]["gain"], .15),
                        jitter(fit["turn"]["a"], .3).clamp(.1, 1.), jitter(fit["turn"]["gain"], .15),
                        fit["turn"]["bias"] + .02 * (2 * rand(k) - 1), .5 + rand(k)], -1)


def move(s, p, cmd, fit, side_gain, gen):
    """One cycle of the stand-in for a batch of riders (in place). Returns crashed-into-a-wall flags."""
    n, dev = s.shape[0], s.device
    v_target = p[:, 1] * cmd[:, 0] + fit["speed"]["bias"]
    side = torch.where(cmd[:, 1] >= 0., side_gain[0], side_gain[1])
    w_target = p[:, 3] * side * cmd[:, 1] + p[:, 4]
    v_new = s[:, 3] + p[:, 0] * (v_target - s[:, 3]) + fit["speed"]["noise"] * p[:, 5] * torch.randn(n, device=dev, generator=gen)
    w_new = s[:, 4] + p[:, 2] * (w_target - s[:, 4]) + fit["turn"]["noise"] * p[:, 5] * torch.randn(n, device=dev, generator=gen)
    v_avg, w_avg = .5 * (s[:, 3] + v_new), .5 * (s[:, 4] + w_new)
    h_mid = s[:, 2] + .5 * w_avg * nt.CYCLE_S
    s[:, 0] += v_avg * torch.cos(h_mid) * nt.CYCLE_S
    s[:, 1] += v_avg * torch.sin(h_mid) * nt.CYCLE_S
    s[:, 2] = torch.atan2(torch.sin(s[:, 2] + w_avg * nt.CYCLE_S), torch.cos(s[:, 2] + w_avg * nt.CYCLE_S))
    lim = nt.ARENA_HALF - nt.WALL_GAP
    into = ((s[:, 0].abs() > lim) & (s[:, 0] * torch.cos(s[:, 2]) * v_avg > 0) |
            (s[:, 1].abs() > lim) & (s[:, 1] * torch.sin(s[:, 2]) * v_avg > 0))
    s[:, :2] = s[:, :2].clamp(-lim, lim)
    s[:, 3], s[:, 4] = v_new, w_new
    return into & (v_avg.abs() > rt.WALL_CRASH_SPEED)


def vel(s):
    return s[:, 3:4] * torch.stack([torch.cos(s[:, 2]), torch.sin(s[:, 2])], -1)


class Game:
    def __init__(self, n, dev, fit, gen):
        self.n, self.dev, self.fit, self.gen = n, dev, fit, gen
        t = fit["turn"]
        self.side_gain = (t.get("gain_left", t["gain"]) / t["gain"], t.get("gain_right", t["gain"]) / t["gain"])
        self.s = [torch.zeros(n, 5, device=dev), torch.zeros(n, 5, device=dev)]   # 0 chaser, 1 runner
        self.p = [torch.zeros(n, 6, device=dev), torch.zeros(n, 6, device=dev)]
        self.last = [torch.zeros(n, 2, device=dev), torch.zeros(n, 2, device=dev)]
        self.prev = [torch.zeros(n, 2, device=dev), torch.zeros(n, 2, device=dev)]
        self.t = torch.zeros(n, dtype=torch.long, device=dev)
        self.opp = [torch.full((n,), -1, dtype=torch.long, device=dev) for _ in range(2)]   # -1 = latest
        self.reset(torch.ones(n, dtype=torch.bool, device=dev), (0, 0))

    def rand(self, *shape):
        return torch.rand(*shape, device=self.dev, generator=self.gen)

    def reset(self, m, pool_sizes):
        k = int(m.sum())
        if k == 0:
            return
        a = new_state(k, self.dev, self.rand)
        # Runner 1.5-5 m away, inside the arena.
        b = a.clone()
        todo = torch.ones(k, dtype=torch.bool, device=self.dev)
        for _ in range(20):
            r = 1.5 + 3.5 * self.rand(k)
            ang = (2 * self.rand(k) - 1) * math.pi
            cand = a[:, :2] + torch.stack([r * torch.cos(ang), r * torch.sin(ang)], -1)
            ok = todo & (cand.abs() <= nt.SAFE_HALF).all(-1)
            b[ok, :2] = cand[ok]
            todo &= ~ok
            if not todo.any():
                break
        b[todo, :2] = a[todo, :2] * .9
        b[:, 2] = (2 * self.rand(k) - 1) * math.pi
        b[:, 3:] = 0.
        for i, st in enumerate((a, b)):
            self.s[i][m] = st
            self.p[i][m] = stand_in_params(k, self.fit, self.dev, self.rand)
            self.last[i][m] = 0.
            self.prev[i][m] = 0.
            # Opponent of side i: latest (-1) or one from the other side's pool.
            ps = pool_sizes[1 - i]
            pick = torch.full((k,), -1, dtype=torch.long, device=self.dev)
            if ps:
                old = self.rand(k) < POOL_PROB
                pick[old] = (self.rand(int(old.sum())) * ps).long()
            self.opp[i][m] = pick
        self.t[m] = 0

    def obs(self, i):
        j = 1 - i
        return nt.obs_from(self.s[i], self.s[j][:, :2], vel(self.s[j]), self.last[i])

    def step(self, cmds, units):
        cmd = [nt.limit_turn_change(cmds[i], self.prev[i]) for i in range(2)]
        self.prev = [c.clone() for c in cmd]
        d0 = torch.linalg.norm(self.s[0][:, :2] - self.s[1][:, :2], dim=-1)
        b0 = torch.atan2(self.s[1][:, 1] - self.s[0][:, 1], self.s[1][:, 0] - self.s[0][:, 0]) - self.s[0][:, 2]
        b0 = torch.atan2(torch.sin(b0), torch.cos(b0)).abs()
        crash = [move(self.s[i], self.p[i], cmd[i], self.fit, self.side_gain, self.gen) for i in range(2)]
        self.t += 1
        d1 = torch.linalg.norm(self.s[0][:, :2] - self.s[1][:, :2], dim=-1)
        b1 = torch.atan2(self.s[1][:, 1] - self.s[0][:, 1], self.s[1][:, 0] - self.s[0][:, 0]) - self.s[0][:, 2]
        b1 = torch.atan2(torch.sin(b1), torch.cos(b1)).abs()
        caught = (d1 < rt.CATCH_RADIUS) & ~crash[0] & ~crash[1]
        timeout = (self.t >= nt.EPISODE_CYCLES) & ~caught & ~crash[0] & ~crash[1]
        ch = [((units[i] - self.last[i]) ** 2).sum(-1) for i in range(2)]
        chaser_wins = (caught | crash[1]).float()
        runner_wins = (timeout | crash[0]).float()
        r0 = (2. * (d0 - d1) + .3 * (b0 - b1) - .05 - .06 * ch[0] + 5. * chaser_wins - 10. * crash[0].float())
        r1 = (rt.runner_reward(d0, d1, ch[1], caught, timeout, cmd[1][:, 0]) + 2. * crash[0].float()
              - 10. * crash[1].float())
        self.last = [u.detach().clone() for u in units]
        done = caught | timeout | crash[0] | crash[1]
        return (r0, r1), done, dict(caught=caught, escaped=timeout, chaser_fell=crash[0], runner_fell=crash[1])


def act(net, pool, opp, obs, sample):
    """Actions for a batch where opp says which network plays each row (-1 latest, k = pool[k])."""
    raw = torch.zeros(obs.shape[0], 2, device=obs.device)
    with torch.no_grad():
        for k in opp.unique().tolist():
            rows = opp == k
            if k < 0:
                d = net.dist(obs[rows])
                raw[rows] = d.sample() if sample else d.mean
            else:
                raw[rows] = pool[k](obs[rows])
    return raw


def ppo_update(net, opt, buf, T, n, gamma=.98, lam=.95, warm=False):
    obs, act_, logp, val, rew, done, mine, last_val = buf
    adv = torch.zeros(T, n, device=obs.device)
    gae = torch.zeros(n, device=obs.device)
    for t in reversed(range(T)):
        nxt = last_val if t == T - 1 else val[t + 1]
        delta = rew[t] + gamma * nxt * (1 - done[t]) - val[t]
        gae = delta + gamma * lam * (1 - done[t]) * gae
        adv[t] = gae
    ret = adv + val
    m = mine.flatten()        # only rows where this side played its latest network
    O, A, LP, ADV, RET = obs.flatten(0, 1)[m], act_.flatten(0, 1)[m], logp.flatten()[m], adv.flatten()[m], ret.flatten()[m]
    ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
    N = O.shape[0]
    for _ in range(5):
        perm = torch.randperm(N, device=obs.device)
        for i in range(0, N, N // 4):
            idx = perm[i:i + N // 4]
            d = net.dist(O[idx])
            ratio = (d.log_prob(A[idx]).sum(-1) - LP[idx]).exp()
            pl = -torch.min(ratio * ADV[idx], ratio.clamp(.8, 1.2) * ADV[idx]).mean()
            vl = (net.critic(O[idx]).squeeze(-1) - RET[idx]).pow(2).mean()
            loss = (0. if warm else pl) + .5 * vl - (0. if warm else .002 * d.entropy().sum(-1).mean())
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()


def train(a):
    dev = torch.device(a.device)
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    torch.manual_seed(a.seed)
    fit = json.loads(open(a.standin).read())
    game = Game(a.envs, dev, fit, gen)
    nets, opts, pools = [], [], [[], []]
    for path in (a.chaser, a.runner):
        net = nt.ActorCritic().to(dev)
        saved = torch.load(path, map_location=dev, weights_only=True)
        net.actor.load_state_dict(saved["actor"])
        if "log_std" in saved:
            net.log_std.data[:] = saved["log_std"].to(dev).clamp(max=-1.)
        nets.append(net)
        opts.append(torch.optim.Adam(net.parameters(), lr=a.lr))
    out = nt.HERE / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log.jsonl", "w")
    T, started = 24, time.time()
    for it in range(a.iters):
        bufs = [dict(obs=[], act=[], logp=[], val=[], rew=[], done=[], mine=[]) for _ in range(2)]
        st = dict(caught=0, escaped=0, chaser_fell=0, runner_fell=0)
        for _ in range(T):
            obs = [game.obs(i) for i in range(2)]
            raws = []
            for i in range(2):
                # Side i plays its latest network in games where side 1-i's opponent pick says so... both sides
                # pick independently: game.opp[i] is the network side i FACES, so side i itself is the latest when
                # game.opp[1-i] == -1.
                own = game.opp[1 - i]
                raw = act(nets[i], [p for p in pools[i]], own, obs[i], sample=True)
                raws.append(raw)
                with torch.no_grad():
                    d = nets[i].dist(obs[i])
                    bufs[i]["logp"].append(d.log_prob(raw).sum(-1))
                    bufs[i]["val"].append(nets[i].critic(obs[i]).squeeze(-1))
                bufs[i]["obs"].append(obs[i]); bufs[i]["act"].append(raw); bufs[i]["mine"].append(own < 0)
            scaled = [nt.scale_action(r) for r in raws]
            rews, done, info = game.step([s[0] for s in scaled], [s[1] for s in scaled])
            for i in range(2):
                bufs[i]["rew"].append(rews[i]); bufs[i]["done"].append(done.float())
            for k in st:
                st[k] += int(info[k].sum())
            game.reset(done, (len(pools[0]), len(pools[1])))
        for i in range(2):
            with torch.no_grad():
                last_val = nets[i].critic(game.obs(i)).squeeze(-1)
            b = bufs[i]
            ppo_update(nets[i], opts[i], (torch.stack(b["obs"]), torch.stack(b["act"]), torch.stack(b["logp"]),
                                          torch.stack(b["val"]), torch.stack(b["rew"]), torch.stack(b["done"]),
                                          torch.stack(b["mine"]), last_val), T, a.envs, warm=it < a.critic_warmup)
        if it % POOL_EVERY == POOL_EVERY - 1:
            for i in range(2):
                snap = nt.ActorCritic().to(dev).actor
                snap.load_state_dict(nets[i].actor.state_dict())
                pools[i].append(snap)
                pools[i][:] = pools[i][-POOL_SIZE:]
        ended = max(sum(st.values()), 1)
        row = dict(iter=it, **{k: v / ended for k, v in st.items()}, elapsed_s=time.time() - started)
        log.write(json.dumps(row) + "\n"); log.flush()
        if it % 20 == 0 or it == a.iters - 1:
            print(f"it {it:4d} caught {row['caught']:.3f} escaped {row['escaped']:.3f} chaser fell "
                  f"{row['chaser_fell']:.3f} runner fell {row['runner_fell']:.3f}  {row['elapsed_s']:.0f}s", flush=True)
    for i, nm in enumerate(("chaser", "runner")):
        torch.save(dict(actor=nets[i].actor.state_dict(), log_std=nets[i].log_std.detach().cpu(), obs_dim=nt.OBS_DIM),
                   out / f"{nm}.pt")
    print("saved", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--chaser", default=str(nt.HERE / "runs" / "chase6" / "navigator.pt"))
    p.add_argument("--runner", default=str(nt.HERE / "runs" / "runner6" / "navigator.pt"))
    p.add_argument("--iters", type=int, default=600)
    p.add_argument("--envs", type=int, default=4096)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--critic-warmup", type=int, default=10)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", default="selfplay1")
    p.add_argument("--standin", default=str(nt.HERE / "standin-m4n.json"))
    train(p.parse_args())
