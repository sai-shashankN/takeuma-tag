"""Stage 3 on the full physics: chaser vs runner, both learning, on two real walkers.

Two GPU worlds step in lockstep (one rider each, same walled arena); each navigator sees where the other rider really
is. Same game rules and rewards as selfplay_train.py (stand-in), but falls are real. Opponent pools as there.
The riders' bodies don't touch: the game ends at CATCH_RADIUS (centre to centre).
"""
import argparse
import json
import time
import torch

import nav_gpu as ng
import nav_train as nt
import runner_train as rt
import selfplay_train as sp
import warp as wp
import mujoco_warp as mjw


def place(w, m, xy):
    e, r = w.env, w.env.rig
    idx = m.nonzero().squeeze(-1)
    with e.scope():
        q = wp.to_torch(e.data.qpos)
        base = r.model.joint("rider_base").qposadr[0]
        q[idx, base] = xy[:, 0]
        q[idx, base + 1] = xy[:, 1]
        mjw.kinematics(e.model, e.data)
        mjw.forward(e.model, e.data)


def world_vel(w):
    h = w.pose()[:, 2]
    return w.meas[:, :1] * torch.stack([torch.cos(h), torch.sin(h)], -1)


def train(a):
    dev = torch.device(a.device)
    torch.manual_seed(a.seed)
    n = a.envs
    W = [ng.RealNav(n, dev, str(ng.DEFAULT_CHECKPOINT), seed=a.seed + 100 * i, moving=False) for i in range(2)]
    all_ = torch.ones(n, dtype=torch.bool, device=dev)
    place(W[1], all_, W[0].goal.clone())
    nets, opts, pools = [], [], [[], []]
    for path in (a.chaser, a.runner):
        net = nt.ActorCritic().to(dev)
        saved = torch.load(path, map_location=dev, weights_only=True)
        net.actor.load_state_dict(saved["actor"])
        net.log_std.data.copy_(saved["log_std"].to(dev).clamp(max=-1.2) if "log_std" in saved
                               else torch.full((2,), -1.2, device=dev))
        nets.append(net)
        opts.append(torch.optim.Adam(net.parameters(), lr=a.lr))
    opp = [torch.full((n,), -1, dtype=torch.long, device=dev) for _ in range(2)]
    out = nt.HERE / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log.jsonl", "w")
    T, started = a.cycles, time.time()

    def new_games(m):
        k = int(m.sum())
        if k == 0:
            return
        for w in W:
            w.reset(m)
        place(W[1], m, W[0].goal[m].clone())
        for i in range(2):
            ps = len(pools[1 - i])
            pick = torch.full((k,), -1, dtype=torch.long, device=dev)
            if ps:
                old = torch.rand(k, device=dev) < a.pool_prob
                pick[old] = (torch.rand(int(old.sum()), device=dev) * ps).long()
            opp[i][m] = pick

    def save(tag=""):
        for i, nm in enumerate(("chaser", "runner")):
            torch.save(dict(actor=nets[i].actor.state_dict(), log_std=nets[i].log_std.detach().cpu(), obs_dim=nt.OBS_DIM),
                       out / f"{nm}{tag}.pt")

    for it in range(a.iters):
        bufs = [dict(obs=[], act=[], logp=[], val=[], rew=[], done=[], mine=[]) for _ in range(2)]
        st = dict(caught=0, escaped=0, chaser_fell=0, runner_fell=0)
        mv = torch.zeros(2, 3, device=dev)     # per side: speed, |turn|, share above 0.5 m/s (latest nets' games)
        mvn = torch.zeros(2, device=dev)
        catch_t = []
        for _ in range(T):
            for i in range(2):
                W[i].goal = W[1 - i].pose()[:, :2].clone()
                W[i].goal_vel = world_vel(W[1 - i])
            obs = [W[i].obs() for i in range(2)]
            p0 = [W[i].pose() for i in range(2)]
            raws = []
            for i in range(2):
                own = opp[1 - i]
                raw = sp.act(nets[i], pools[i], own, obs[i], sample=True)
                with torch.no_grad():
                    d = nets[i].dist(obs[i])
                    bufs[i]["logp"].append(d.log_prob(raw).sum(-1))
                    bufs[i]["val"].append(nets[i].critic(obs[i]).squeeze(-1))
                bufs[i]["obs"].append(obs[i]); bufs[i]["act"].append(raw); bufs[i]["mine"].append(own < 0)
                raws.append(raw)
            scaled = [nt.scale_action(r) for r in raws]
            ch = [((scaled[i][1] - W[i].last_cmd) ** 2).sum(-1) for i in range(2)]
            infos = [W[i].step(*scaled[i])[2] for i in range(2)]
            p1 = [W[i].pose() for i in range(2)]
            d0 = torch.linalg.norm(p0[0][:, :2] - p0[1][:, :2], dim=-1)
            d1 = torch.linalg.norm(p1[0][:, :2] - p1[1][:, :2], dim=-1)

            def bear(p):
                b = torch.atan2(p[1][:, 1] - p[0][:, 1], p[1][:, 0] - p[0][:, 0]) - p[0][:, 2]
                return torch.atan2(torch.sin(b), torch.cos(b)).abs()
            cf, rf = infos[0]["fell"], infos[1]["fell"] & ~infos[0]["fell"]
            caught = (d1 < rt.CATCH_RADIUS) & ~cf & ~rf
            timeout = (W[0].t >= nt.EPISODE_CYCLES) & ~caught & ~cf & ~rf
            r0 = torch.where(cf, torch.full_like(d0, -a.chaser_fall),
                             2. * (d0 - d1) + .3 * (bear(p0) - bear(p1)) - .05 - .06 * ch[0] + 5. * (caught | rf).float())
            r1 = torch.where(infos[1]["fell"], torch.full_like(d0, -10.),
                             rt.runner_reward(d0, d1, ch[1], caught, timeout, infos[1]["cmd"][:, 0]) + 2. * cf.float())
            done = caught | timeout | cf | infos[1]["fell"]
            for i, r in enumerate((r0, r1)):
                bufs[i]["rew"].append(r); bufs[i]["done"].append(done.float())
            for i in range(2):
                mine = (opp[1 - i] < 0).float()
                mv[i, 0] += (W[i].meas[:, 0] * mine).sum()
                mv[i, 1] += (W[i].meas[:, 1].abs() * mine).sum()
                mv[i, 2] += ((W[i].meas[:, 0] > .5).float() * mine).sum()
                mvn[i] += mine.sum()
            if caught.any():
                catch_t.append(W[0].t[caught].float() * nt.CYCLE_S)
            for k, v in dict(caught=caught, escaped=timeout, chaser_fell=cf, runner_fell=rf).items():
                st[k] += int(v.sum())
            new_games(done)
        for i in range(2):
            W[i].goal = W[1 - i].pose()[:, :2].clone()
            W[i].goal_vel = world_vel(W[1 - i])
            with torch.no_grad():
                last_val = nets[i].critic(W[i].obs()).squeeze(-1)
            b = bufs[i]
            sp.ppo_update(nets[i], opts[i], (torch.stack(b["obs"]), torch.stack(b["act"]), torch.stack(b["logp"]),
                                             torch.stack(b["val"]), torch.stack(b["rew"]), torch.stack(b["done"]),
                                             torch.stack(b["mine"]), last_val), T, n, warm=it < a.critic_warmup)
        if it % a.pool_every == a.pool_every - 1:
            for i in range(2):
                snap = nt.ActorCritic().to(dev).actor
                snap.load_state_dict(nets[i].actor.state_dict())
                pools[i].append(snap)
                pools[i][:] = pools[i][-sp.POOL_SIZE:]
        ended = max(sum(st.values()), 1)
        mv = (mv / mvn.clamp(min=1)[:, None]).tolist()
        row = dict(iter=it, **{k: v / ended for k, v in st.items()}, games=ended,
                   chaser_speed=mv[0][0], chaser_turn=mv[0][1], chaser_fast=mv[0][2],
                   runner_speed=mv[1][0], runner_turn=mv[1][1], runner_fast=mv[1][2],
                   catch_time_s=float(torch.cat(catch_t).mean()) if catch_t else 0., critic_warmup=it < a.critic_warmup,
                   elapsed_s=time.time() - started)
        log.write(json.dumps(row) + "\n"); log.flush()
        print(f"it {it:4d} caught {row['caught']:.3f} escaped {row['escaped']:.3f} chaser fell {row['chaser_fell']:.3f} "
              f"runner fell {row['runner_fell']:.3f} | speed C {mv[0][0]:.2f} R {mv[1][0]:.2f} "
              f"turn C {mv[0][1]:.2f} R {mv[1][1]:.2f} catch {row['catch_time_s']:.1f}s {'(critic warm-up) ' if it < a.critic_warmup else ''}"
              f"{row['elapsed_s']:.0f}s", flush=True)
        if (it + 1) % 25 == 0:
            save(f"-{it + 1}")
    save()
    print("saved", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--chaser", default=str(nt.HERE / "runs" / "chase6" / "navigator.pt"))
    p.add_argument("--runner", default=str(nt.HERE / "runs" / "runner6" / "navigator.pt"))
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--envs", type=int, default=2048)
    p.add_argument("--cycles", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--critic-warmup", type=int, default=8)
    p.add_argument("--pool-every", type=int, default=20)
    p.add_argument("--pool-prob", type=float, default=.3, help="share of games against an older opponent")
    p.add_argument("--chaser-fall", type=float, default=10., help="chaser's fall penalty")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", default="selfplay-real1")
    train(p.parse_args())
