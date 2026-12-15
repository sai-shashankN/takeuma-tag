"""Chaser vs runner on the full physics: two real walkers, each steered by its navigator, each seeing the other.

The two riders run in two parallel copies of the walled arena (one GPU world each) that step in lockstep, and each
navigator is told where the other rider actually is. The bodies don't touch each other here: the game ends at
CATCH_RADIUS (centre to centre) before that matters much. Falls are real.

Writes runs/NAME/match.json and two-rider replays runs/NAME/game-K.qpos.npz for the two-rider arena model
(rig/takeuma_v4.2-arena2.xml: chaser = first rider, runner = second).
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

import nav_gpu as ng
import nav_train as nt
import runner_train as rt
import warp as wp
import mujoco_warp as mjw


def place(w, xy):
    """Move every env's rider in world w to xy (keeps the rest of the pose)."""
    e, r = w.env, w.env.rig
    with e.scope():
        q = wp.to_torch(e.data.qpos)
        base = r.model.joint("rider_base").qposadr[0]
        q[:, base] = xy[:, 0]
        q[:, base + 1] = xy[:, 1]
        mjw.kinematics(e.model, e.data)
        mjw.forward(e.model, e.data)


def world_vel(w):
    h = w.pose()[:, 2]
    return w.meas[:, :1] * torch.stack([torch.cos(h), torch.sin(h)], -1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--chaser", default="runs/chase6/navigator.pt")
    p.add_argument("--runner", default="runs/runner6/navigator.pt")
    p.add_argument("--games", type=int, default=256)
    p.add_argument("--keep", type=int, default=6, help="games to save as replays")
    p.add_argument("--name", default="match")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    dev, n = "cuda:0", a.games
    nets = []
    for path in (a.chaser, a.runner):
        net = nt.ActorCritic().actor.to(dev)
        net.load_state_dict(torch.load(path, map_location=dev, weights_only=True)["actor"])
        nets.append(net)
    W = [ng.RealNav(n, dev, str(ng.DEFAULT_CHECKPOINT), seed=a.seed + 100 * i, moving=False) for i in range(2)]
    # Runner starts where the chaser world placed its goal (1-5 m away, inside the arena).
    place(W[1], W[0].goal.clone())
    for w in W:
        w.record, w.record_n = [], a.keep
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    res = {k: torch.zeros(n, dtype=torch.bool, device=dev) for k in ("caught", "escaped", "chaser_fell", "runner_fell")}
    t_end = torch.full((n,), nt.EPISODE_CYCLES, device=dev)
    start_d = torch.linalg.norm(W[0].pose()[:, :2] - W[1].pose()[:, :2], dim=-1)
    # Movement metrics, summed over the cycles each game is still running (per side: 0 chaser, 1 runner).
    spd, trn, fast, nstep = (torch.zeros(2, n, device=dev) for _ in range(4))
    path = torch.zeros(2, n, device=dev)
    closest = start_d.clone()
    for t in range(nt.EPISODE_CYCLES):
        for i in range(2):
            o = W[1 - i]
            W[i].goal = o.pose()[:, :2].clone()
            W[i].goal_vel = world_vel(o)
        cmds = []
        with torch.no_grad():
            for i in range(2):
                cmds.append(nt.scale_action(nets[i](W[i].obs())))
        prev = [W[i].pose()[:, :2].clone() for i in range(2)]
        infos = [W[i].step(*cmds[i])[2] for i in range(2)]
        for i in range(2):
            a_ = alive.float()
            spd[i] += W[i].meas[:, 0] * a_
            trn[i] += W[i].meas[:, 1].abs() * a_
            fast[i] += (W[i].meas[:, 0] > .5).float() * a_
            path[i] += torch.linalg.norm(W[i].pose()[:, :2] - prev[i], dim=-1) * a_
            nstep[i] += a_
        d = torch.linalg.norm(W[0].pose()[:, :2] - W[1].pose()[:, :2], dim=-1)
        cf, rf = infos[0]["fell"], infos[1]["fell"]
        ev = dict(chaser_fell=cf & alive, runner_fell=rf & alive & ~cf,
                  caught=(d < rt.CATCH_RADIUS) & ~cf & ~rf & alive)
        if t == nt.EPISODE_CYCLES - 1:
            ev["escaped"] = alive & ~ev["chaser_fell"] & ~ev["runner_fell"] & ~ev["caught"]
        for k, v in ev.items():
            res[k] |= v
            t_end[v] = t + 1
        closest = torch.where(alive, torch.minimum(closest, d), closest)
        alive &= ~(ev["chaser_fell"] | ev["runner_fell"] | ev["caught"])
    out = nt.HERE / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    qa, qb = torch.stack(W[0].record).numpy(), torch.stack(W[1].record).numpy()
    for k in range(a.keep):
        steps = int(t_end[k].item()) * ng.CYCLE_STEPS
        np.savez_compressed(out / f"game-{k}.qpos.npz", qpos=np.concatenate([qa[:steps, k], qb[:steps, k]], -1),
                            t=np.arange(steps) * .02)
    summary = {k: int(v.sum()) for k, v in res.items()}
    summary.update(games=n, chaser_wins=summary["caught"] + summary["runner_fell"],
                   runner_wins=summary["escaped"] + summary["chaser_fell"],
                   mean_catch_time_s=float((t_end[res["caught"]] * nt.CYCLE_S).mean()) if res["caught"].any() else 0.,
                   mean_start_distance_m=float(start_d.mean()),
                   **{f"{nm}_{k}": v for i, nm in enumerate(("chaser", "runner")) for k, v in dict(
                       mean_speed_mps=float(spd[i].sum() / nstep[i].sum()),
                       mean_abs_turn_radps=float(trn[i].sum() / nstep[i].sum()),
                       share_above_0_5mps=float(fast[i].sum() / nstep[i].sum())).items()},
                   chaser_path_vs_straight=float((path[0][res["caught"]] / start_d[res["caught"]].clamp(min=.5)).mean())
                   if res["caught"].any() else 0.,
                   escaped_closest_m=float(closest[res["escaped"]].mean()) if res["escaped"].any() else 0.,
                   games_kept=[dict(game=k, result=next(r for r in res if res[r][k]), time_s=float(t_end[k]) * nt.CYCLE_S)
                               for k in range(a.keep)])
    (out / "match.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
