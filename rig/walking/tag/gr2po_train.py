"""GR2PO (critic-free, arXiv 2609.19850) for the runner on the stand-in, as a side-by-side test against PPO.

Every round plays whole games: all envs reset together, then up to EPISODE_CYCLES decisions. Per env the
discounted return to the end of its game is G_t = r_t + gamma * G_{t+1}; at each decision index t the returns of
the envs still playing are normalised (mean / sample std) into the advantage, clipped to +-ADV_CLIP, and used in
the usual clipped PPO objective with an entropy bonus. No critic. Samples after a game ended are left out.
"""
import argparse
import json
import time
import torch
import torch.nn as nn

import nav_train as nt
import runner_train as rt

ADV_CLIP = 3.          # not given in the paper


def train(a):
    dev = torch.device(a.device)
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    torch.manual_seed(a.seed)
    fit = json.loads(open(a.standin).read())
    env = rt.RunnerSchool(a.envs, dev, fit, gen, moving=True)
    net = nt.ActorCritic().to(dev)
    opt = torch.optim.Adam([p for n, p in net.named_parameters() if not n.startswith("critic")], lr=3e-4)
    out = nt.HERE / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log.jsonl", "w")
    T, gamma, steps, started = nt.EPISODE_CYCLES, .98, 0, time.time()
    for it in range(a.iters):
        env.reset(torch.ones(a.envs, dtype=torch.bool, device=dev))
        alive = torch.ones(a.envs, dtype=torch.bool, device=dev)
        obs_b, act_b, logp_b, rew_b, done_b, live_b = [], [], [], [], [], []
        esc = caught = 0
        for t in range(T):
            obs = env.obs()
            with torch.no_grad():
                d = net.dist(obs)
                raw = d.sample()
                logp = d.log_prob(raw).sum(-1)
            cmd, unit = nt.scale_action(raw)
            rew, done, info = env.step(cmd, unit)
            obs_b.append(obs); act_b.append(raw); logp_b.append(logp)
            rew_b.append(rew * alive); done_b.append((done | ~alive).float()); live_b.append(alive.clone())
            esc += int((info["reached"] & alive).sum()); caught += int((info["off"] & alive).sum())
            steps += int(alive.sum())
            alive = alive & ~done
            if not alive.any():
                break
        n_t = len(rew_b)
        G = torch.zeros(n_t, a.envs, device=dev)
        nxt = torch.zeros(a.envs, device=dev)
        for t in reversed(range(n_t)):
            nxt = rew_b[t] + gamma * (1 - done_b[t]) * nxt
            G[t] = nxt
        L = torch.stack(live_b)
        adv = torch.zeros_like(G)
        for t in range(n_t):
            g = G[t][L[t]]
            if g.numel() > 1:
                adv[t][L[t]] = ((g - g.mean()) / (g.std() + 1e-6)).clamp(-ADV_CLIP, ADV_CLIP)
        m = L.flatten()
        O, A, LP, ADV = (torch.stack(obs_b).flatten(0, 1)[m], torch.stack(act_b).flatten(0, 1)[m],
                         torch.stack(logp_b).flatten(0, 1)[m], adv.flatten()[m])
        n = O.shape[0]
        for _ in range(5):
            perm = torch.randperm(n, device=dev)
            for i in range(0, n, n // 4):
                idx = perm[i:i + n // 4]
                d = net.dist(O[idx])
                ratio = (d.log_prob(A[idx]).sum(-1) - LP[idx]).exp()
                pl = -torch.min(ratio * ADV[idx], ratio.clamp(.8, 1.2) * ADV[idx]).mean()
                loss = pl - .002 * d.entropy().sum(-1).mean()
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
        ended = max(esc + caught, 1)
        row = dict(iter=it, success=esc / ended, off=caught / ended, env_steps=steps, elapsed_s=time.time() - started)
        log.write(json.dumps(row) + "\n"); log.flush()
        if it % 20 == 0 or it == a.iters - 1:
            print(f"it {it:4d} escaped {row['success']:.3f} caught {row['off']:.3f} steps {steps / 1e6:.1f}M "
                  f"{row['elapsed_s']:.0f}s", flush=True)
        if steps >= a.max_steps:
            print(f"step budget reached at it {it}")
            break
    torch.save(dict(actor=net.actor.state_dict(), log_std=net.log_std.detach().cpu(), obs_dim=nt.OBS_DIM),
               out / "navigator.pt")
    print("saved", out / "navigator.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--iters", type=int, default=1000)
    p.add_argument("--max-steps", type=int, default=400 * 24 * 4096, help="same decision budget as the PPO runner")
    p.add_argument("--envs", type=int, default=4096)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", default="runner-gr2po")
    p.add_argument("--standin", default=str(nt.HERE / "standin-m4n.json"))
    train(p.parse_args())
