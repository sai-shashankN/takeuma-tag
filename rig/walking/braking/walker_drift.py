"""How differently does a fine-tuned walker really act? Compares executed (clamped) joint commands with the original's
on the same states, visited by the original with its training noise. Usage: walker_drift.py CHECKPOINT ..."""
import sys
import torch
import walker_tune as t

saved0 = torch.load(t.DEFAULT_CHECKPOINT, weights_only=True, map_location="cpu")
env = t.TuneEnv(1024, "cuda:0", 5, [t.TRAIN_BANK], -5.)
ppo = t.TunePPO(env, saved0, 0)
actors = {}
for path in sys.argv[1:]:
    a = t.deepcopy(ppo.actor); a.load_state_dict(torch.load(path, weights_only=True, map_location="cpu")["actor_state_dict"])
    actors[path] = a.eval()
nu = env.open.rig.model.nu
N = torch.distributions.Normal(0., 1.)
z_all, out = [], {p: torch.zeros(4, 3, device=env.device, dtype=torch.float64) for p in actors}
n = torch.zeros(3, device=env.device, dtype=torch.float64)
with torch.no_grad():
    for step in range(300):
        obs = env.get_observations()
        mu, sd = (x[:, :nu] for x in t.policy_parameters(ppo.actor, obs))
        if step >= 50 and step % 5 == 0:
            z_all.append((mu.abs() / sd).flatten().cpu())
            p = N.cdf(mu / sd)
            n += torch.bincount(env.group, minlength=3)
            for path, actor in actors.items():
                m2 = t.policy_parameters(actor, obs)[0][:, :nu]; q = N.cdf(m2 / sd)
                e = 1e-9; p_, q_ = p.double().clamp(e, 1 - e), q.double().clamp(e, 1 - e)
                kl = (q_ * (q_ / p_).log() + (1 - q_) * ((1 - q_) / (1 - p_)).log()).sum(1)
                v = torch.stack(((mu.sign() != m2.sign()).double().mean(1), (p - q).abs().double().mean(1), kl,
                                 .5 * ((m2 - mu) / sd).square().sum(1).double()))
                out[path].index_add_(1, env.group, v)
        action = ppo.actor(obs); a = action + torch.randn_like(action) * t.policy_parameters(ppo.actor, obs)[1]
        env.step(a)
z = torch.cat(z_all)
print("joints: |mean|/noise quantiles 5,10,25,50,75%:", [round(float(z.kthvalue(max(1, int(q * len(z)))).values), 2) for q in (.05, .1, .25, .5, .75)],
      "| share within 1 noise std of switching %.1f%%, within 2 %.1f%%" % (100 * (z < 1).float().mean(), 100 * (z < 2).float().mean()))
for path, v in out.items():
    print(path)
    for i, g in enumerate(t.GROUPS):
        r = (v[:, i] / n[i]).tolist()
        print("   %-6s switched %.2f%% | change in switch chance %.2f pts | executed KL %.4f | raw joint KL %.4f" % (g, 100 * r[0], 100 * r[1], r[2], r[3]))
